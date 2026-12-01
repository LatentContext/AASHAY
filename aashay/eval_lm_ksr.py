"""End-to-end next-word KSR@5 of the full system: CPU shortlist (v2 = current production predictor, v3 = new) -> top-K re-scored by BLOOM-560m + a per-language LoRA adapter,
mixed exactly as lm_rerank.py:  final = w_cpu * cpu_score / sum + (1 - w_cpu) * softmax(LM log-probs)   (K = 50, w_cpu = 0.1 by default).
Both CPU stacks are TRAINED ON aac_train ONLY (v3 also on the enlarged text).  Method:
  1. the harness only ever asks for (context, prefix) at every prefix length of every word, so all CPU shortlists are precomputed in parallel (fork pool);
  2. LM scores are computed once per (context, candidate): the context is encoded once and its attention cache is shared by every candidate (only the candidate tokens
     are run), which is numerically the same as lm_rerank's full-sequence scoring (checked by --selftest) and ~5x cheaper;
  3. ksr.replay then runs on lookups only.  Several systems share the same LM scores.
   python3 eval_lm_ksr.py --split dev --cpu v2 v3 --adapters old=../indic-generative-aac/backend/lm_adapters new=train/ckpt/lm_adapters_v3 --baseline v2:old
   python3 eval_lm_ksr.py --selftest --device cpu"""
import argparse, json, math, multiprocessing as mp, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "train"))
from aashay_lm import ksr, v3, text
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--cpu", nargs="+", default=["v2", "v3"])
ap.add_argument("--adapters", nargs="*", default=[], help="name=dir (dir has <lang>.pt); 'none' is always evaluated"); ap.add_argument("--k", type=int, default=50); ap.add_argument("--w-cpu", type=float, default=0.1)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=13); ap.add_argument("--device", default="cuda"); ap.add_argument("--general", type=int, default=200000)
ap.add_argument("--grid", action="store_true", help="also evaluate shortlist sizes K in {20,30,50} and CPU weights w in {0.05,0.1,0.2,0.4} (extra systems named <cpu>:<adapter>:k<K>:w<W>)"); ap.add_argument("--baseline", default="v2:old"); ap.add_argument("--tag", default=""); ap.add_argument("--selftest", action="store_true")
ap.add_argument("--lms", nargs="*", default=[], help="name=model[,weights=DIR][,lora=ADAPTER.pt][,case=auto|lower][,bos=TOKEN]: any Hugging Face causal LM (OPT, BLOOM, ...) scored with the SAME definition as the BLOOM re-ranker, log P(candidate | start token + context), "
                "full sequences, optionally with the reference system's automatic casing of the context; e.g. opt350=facebook/opt-350m,case=auto")
ap.add_argument("--w-extra", nargs="*", type=float, default=[], help="extra CPU weights evaluated for every LM system next to --w-cpu (system name gets :w<W>); 0 = the LM alone ranks the shared shortlist")
ap.add_argument("--aac-name", default="aac_train", help="AAC training text of the CPU stacks when that file exists for the language (English: aac_train_whole = whole messages, as evaluated; default aac_train = split into sentences)")
ap.add_argument("--tau-extra", nargs="*", type=float, default=[], help="temperatures T of the LM scores, softmax(logp / T), evaluated for every LM system at --w-cpu and at each --w-extra weight above 0 (system name gets :w<W>:t<T>); the deployed mixture is T = 1"); a = ap.parse_args()
LANGS = a.langs.split(","); COR = f"{HERE}/data/corpora"
def rd(lang, name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

# ---------------------------------------------------------------------------------------------------------------- LM scoring with a shared context cache
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora
DEV = torch.device(a.device); tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m"); BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else BOS
def load_model(adapter_dir=None):
    m = AutoModelForCausalLM.from_pretrained("bigscience/bloom-560m", torch_dtype=torch.float32).to(DEV).eval(); m.requires_grad_(False); ad = {}
    if adapter_dir:
        first = None
        for l in LANGS:
            p = os.path.join(adapter_dir, l + ".pt")
            if os.path.exists(p):
                s = torch.load(p, map_location="cpu"); s = s["lora"] if "lora" in s else s; ad[l] = {k: v.float().to(DEV) for k, v in s.items()}; first = first or s
        r = next(v.shape[1] for k, v in first.items() if k.endswith(".A")); add_lora(m, r, 2 * r)
    return m, ad
@torch.no_grad()
def lm_scores(m, ctx, cands):
    """log P(candidate tokens | BOS + context), lm_rerank's definition, with the context encoded once"""
    base = [BOS] + (tok(" ".join(ctx), add_special_tokens=False)["input_ids"] if ctx else [])
    ws = tok([(" " if ctx else "") + w for w in cands], add_special_tokens=False)["input_ids"]
    o = m.transformer(input_ids=torch.tensor([base], device=DEV), use_cache=True)
    lp0 = torch.log_softmax(m.lm_head(o.last_hidden_state[:, -1]).float(), -1)[0]
    res = lp0[torch.tensor([w[0] for w in ws], device=DEV)].tolist()
    # memory bound (BLOOM has 250k word pieces): candidates are grouped by length, a group holds at most ~0.25 GB of logits (one rare 50-piece word used to make the whole group of 64 need 3.6 GB),
    # the attention cache copied per candidate is limited too, and an out-of-memory error (the app's speech engine shares the card) is retried after a pause, then with half the group.
    # Only the grouping changes, not a score (agreement with the one-by-one definition is the --selftest).
    multi = sorted((i for i, w in enumerate(ws) if len(w) > 1), key=lambda i: len(ws[i]))
    V = m.config.vocab_size; budget = max(8, int(2.5e8 / (4 * V))); kvb = 2 * m.config.n_layer * m.config.hidden_size * 4; kv_budget = float(os.environ.get("AAC_SCORE_KV_GB", "0.6")) * 1e9
    def run(part):
        n = len(part); T = max(len(ws[i]) for i in part) - 1
        feed = torch.full((n, T), PAD, dtype=torch.long); att = torch.zeros((n, len(base) + T), dtype=torch.long); att[:, :len(base)] = 1
        tgt = torch.zeros((n, T), dtype=torch.long); msk = torch.zeros((n, T))
        for j, i in enumerate(part):
            t = ws[i]; k = len(t) - 1; feed[j, :k] = torch.tensor(t[:-1]); att[j, len(base):len(base) + k] = 1; tgt[j, :k] = torch.tensor(t[1:]); msk[j, :k] = 1
        past = tuple((kk.repeat(n, 1, 1, 1), vv.repeat(n, 1, 1, 1)) for kk, vv in o.past_key_values)
        h = m.transformer(input_ids=feed.to(DEV), attention_mask=att.to(DEV), past_key_values=past).last_hidden_state
        nll = torch.nn.functional.cross_entropy(m.lm_head(h).reshape(n * T, -1).float(), tgt.to(DEV).reshape(-1), reduction="none").reshape(n, T)
        return ((-nll) * msk.to(DEV)).sum(1).tolist()
    def safe(part, tries=0):
        try: return run(part)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); time.sleep(5 + 5 * tries)
            if tries < 6: return safe(part, tries + 1)
            if len(part) == 1: raise
            mid = len(part) // 2; return safe(part[:mid]) + safe(part[mid:])
    s = 0
    while s < len(multi):
        e = s + 1
        while e < len(multi) and (e + 1 - s) * (len(ws[multi[e]]) - 1) <= budget and e - s < 256 and (e + 1 - s) * (len(base) + len(ws[multi[e]])) * kvb <= kv_budget: e += 1
        part = multi[s:e]; s = e
        for i, v in zip(part, safe(part)): res[i] += v
    return res
@torch.no_grad()
def lm_scores_naive(m, ctx, cands):                  # lm_rerank._logp, kept for the self-test
    base = [BOS] + (tok(" ".join(ctx), add_special_tokens=False)["input_ids"] if ctx else []); out = []
    for w in cands:
        ids = base + tok((" " if ctx else "") + w, add_special_tokens=False)["input_ids"]; h = m.transformer(input_ids=torch.tensor([ids], device=DEV)).last_hidden_state[:, len(base) - 1:]
        lp = torch.log_softmax(m.lm_head(h).float(), -1)[0]; out.append(sum(float(lp[k, t]) for k, t in enumerate(ids[len(base):])))
    return out
if a.selftest:
    m, ad = load_model(os.path.join(ROOT, "indic-generative-aac", "backend", "lm_adapters")); m.load_state_dict(ad["hi"], strict=False); worst = 0
    for ctx, cands in ((["मुझे", "पानी"], ["चाहिए", "पीना", "दीजिए", "है", "बहुत", "क्या"]), ([], ["मैं", "आप", "यह", "हम"]), (["मैं", "घर", "जाना"], ["चाहता", "चाहती", "है", "हूँ", "नहीं"])):
        x, y = lm_scores(m, ctx, cands), lm_scores_naive(m, ctx, cands); worst = max(worst, max(abs(p - q) for p, q in zip(x, y))); print(ctx, [round(v, 3) for v in x], "max |diff| vs naive", max(abs(p - q) for p, q in zip(x, y)))
    print("SELFTEST", "PASS" if worst < 2e-3 else "FAIL", worst); sys.exit(0 if worst < 2e-3 else 1)

from lm_scoring import lmscore                                               # any causal LM, one scoring definition (lm_rerank's): scores_cached, checked against scores_naive by lmscore.py's selftest

# ---------------------------------------------------------------------------------------------------------------- CPU stacks (train-only)
def build_cpu(lang):
    out = {}; aac = rd(lang, a.aac_name if os.path.exists(f"{COR}/{lang}/{a.aac_name}.txt") else "aac_train")
    if "v2" in a.cpu:
        sents = [" ".join(P2.words_of(x, lang)) for x in aac]; out["v2"] = P2.LangModel(lang, [s for s in sents if s])
    if "v3" in a.cpu:
        block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(lang, n)}; gen = rd(lang, "general"); random.Random(5).shuffle(gen)
        big = rd(lang, "conversational") + gen[:a.general] + aac + rd(lang, "aac_mt"); f = lambda L: [x for x in L if " ".join(P2.words_of(x, lang)) not in block]; out["v3"] = v3.V3(lang, f(aac), f(big))
    return out
t0 = time.time(); CPU = {l: build_cpu(l) for l in LANGS}; print(f"cpu stacks built {time.time()-t0:.0f}s", flush=True)
MSG = {l: rd(l, a.split)[:a.limit or None] for l in LANGS}
def norm_ctx(lang, ctx): return [w for t in ctx for w in P2.words_of(t, lang)]
def norm_pre(lang, prefix): return "".join(P2.words_of(prefix, lang)) if prefix else ""
def calls_of(lang):
    s = set()
    for msg in MSG[lang]:
        ws = msg.split(" ")
        for i, w in enumerate(ws):
            wu = text.units(w)
            for typed in range(len(wu)): s.add((tuple(ws[:i]), "".join(wu[:typed])))
    return sorted(s)
def rank_chunk(t):
    lang, name, chunk = t; mdl = CPU[lang][name]; out = {}
    for ctx, prefix in chunk:
        c, p = norm_ctx(lang, ctx), norm_pre(lang, prefix); r = mdl.rank(c, p)[:a.k] if name == "v3" else mdl.rank(c, p)[:a.k]; out[(ctx, prefix)] = r
    return t[:2], out
SHORT = {}
for lang in LANGS:
    calls = calls_of(lang); t1 = time.time(); n = a.workers * 6; chunks = [calls[i::n] for i in range(n)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for name in CPU[lang]:
            d = {}
            for _, part in pool.imap_unordered(rank_chunk, [(lang, name, ch) for ch in chunks]): d.update(part)
            SHORT[(lang, name)] = d
    print(f"{lang}: {len(MSG[lang])} messages, {len(calls)} distinct predictor calls, shortlists for {list(CPU[lang])} in {time.time()-t1:.0f}s", flush=True)

# ---------------------------------------------------------------------------------------------------------------- evaluate systems
def replay_all(lang, pred): return [ksr.replay(msg, pred) for msg in MSG[lang]]
def mixed(lang, name, lmcache, K=None, W=None, T=1.0):
    K = K or a.k; W = a.w_cpu if W is None else W
    def pred(ctx, prefix, k):
        lst = SHORT[(lang, name)][(tuple(ctx), prefix)][:K]
        if lmcache is None: return [w for _, w in lst[:k]]
        lp = lmcache[tuple(norm_ctx(lang, ctx))]; x = [lp[w] for _, w in lst]; mx = max(x); e = [math.exp((v - mx) / T) for v in x]; z = sum(e); zc = sum(s for s, _ in lst) or 1.0
        mx_ = sorted(((W * s / zc + (1 - W) * p / z, w) for (s, w), p in zip(lst, e)), key=lambda t: -t[0]); return [w for _, w in mx_[:k]]
    return pred
def boot(x, y, reps=3000, seed=7):
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]; lx = sum(x[i][0] for i in ix); ly = sum(y[i][0] for i in ix)
        d.append(100 * (lx - sum(x[i][1] for i in ix)) / lx - 100 * (ly - sum(y[i][1] for i in ix)) / ly)
    d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
ksr_of = lambda items: round(100 * (sum(i[0] for i in items) - sum(i[1] for i in items)) / sum(i[0] for i in items), 2)
R = {l: {} for l in LANGS}
for lang in LANGS:                                                                    # CPU-only systems
    for name in CPU[lang]: R[lang][f"{name}:none"] = replay_all(lang, mixed(lang, name, None))
for spec in a.adapters:
    aname, adir = spec.split("=", 1); m, ad = load_model(adir)
    for lang in LANGS:
        if lang not in ad: continue
        m.load_state_dict(ad[lang], strict=False); t1 = time.time(); need = {}
        for name in CPU[lang]:
            for (ctx, prefix), lst in SHORT[(lang, name)].items(): need.setdefault(tuple(norm_ctx(lang, ctx)), set()).update(w for _, w in lst)
        cache = {}
        for i, (c, ws) in enumerate(sorted(need.items(), key=lambda kv: len(kv[0]))):
            ws = sorted(ws); cache[c] = dict(zip(ws, lm_scores(m, list(c), ws)))
            if i % 500 == 0: print(f"   [{aname}] {lang}: LM scored {i}/{len(need)} contexts, {time.time()-t1:.0f}s", flush=True)
        for name in CPU[lang]:
            R[lang][f"{name}:{aname}"] = replay_all(lang, mixed(lang, name, cache))
            if a.grid:
                for K in (20, 30, 50):
                    for W in (0.05, 0.1, 0.2, 0.4):
                        if (K, W) != (a.k, a.w_cpu): R[lang][f"{name}:{aname}:k{K}:w{W}"] = replay_all(lang, mixed(lang, name, cache, K, W))
        print(f"   [{aname}] {lang}: done in {time.time()-t1:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()
TIMING = {}
for spec in a.lms:                                                                    # any causal LM, one scoring definition for all of them
    lname, rest = spec.split("=", 1); parts = rest.split(","); model_id = parts[0]; opt = dict(p.split("=", 1) for p in parts[1:]); case = opt.get("case", "lower")
    gm, gtok, gbos, gpad = lmscore.load_generic(model_id, DEV, opt.get("weights"), opt.get("lora"), opt.get("bos"))
    for lang in LANGS:
        t1 = time.time(); need = {}
        for name in CPU[lang]:
            for (ctx, prefix), lst in SHORT[(lang, name)].items(): need.setdefault(tuple(norm_ctx(lang, ctx)), set()).update(w for _, w in lst)
        cache = {}; npairs = 0
        for i, (c, ws) in enumerate(sorted(need.items(), key=lambda kv: len(kv[0]))):
            ws = sorted(ws); cache[c] = dict(zip(ws, lmscore.scores_cached(gm, gtok, gbos, gpad, DEV, list(c), ws, case))); npairs += len(ws)
            if i % 500 == 0: print(f"   [{lname}] {lang}: LM scored {i}/{len(need)} contexts, {time.time()-t1:.0f}s", flush=True)
        dt = time.time() - t1; TIMING[f"{lname}:{lang}"] = {"contexts": len(need), "candidates_scored": npairs, "seconds": round(dt, 1), "ms_per_context": round(1000 * dt / max(1, len(need)), 2), "case": case, "model": model_id, "weights": opt.get("weights"), "lora": opt.get("lora"), "bos": opt.get("bos") or "default"}
        for name in CPU[lang]:
            R[lang][f"{name}:{lname}"] = replay_all(lang, mixed(lang, name, cache))
            for W in a.w_extra: R[lang][f"{name}:{lname}:w{W}"] = replay_all(lang, mixed(lang, name, cache, None, W))
            for T in a.tau_extra:
                for W in sorted({a.w_cpu, *a.w_extra} - {0.0}): R[lang][f"{name}:{lname}:w{W}:t{T}"] = replay_all(lang, mixed(lang, name, cache, None, W, T))
        print(f"   [{lname}] {lang}: done in {dt:.0f}s", flush=True)
    del gm; torch.cuda.empty_cache()
final = {"split": a.split, "k": a.k, "w_cpu": a.w_cpu, "baseline": a.baseline, "adapters": a.adapters, "lms": a.lms, "lm_timing": TIMING, "languages": {}}
for lang in LANGS:
    base = R[lang].get(a.baseline); final["languages"][lang] = {}
    for sysname, items in R[lang].items():
        e = {"ksr5": ksr_of(items), "items": len(items)}
        if base is not None and sysname != a.baseline: e["minus_baseline_ci95"] = boot(items, base)
        final["languages"][lang][sysname] = e
    json.dump({k: v for k, v in R[lang].items()}, open(f"{HERE}/results/per_item_lmksr{a.tag}_{a.split}_{lang}.json", "w"))
json.dump(final, open(f"{HERE}/results/lm_ksr{a.tag}_{a.split}.json", "w"), indent=1)
for lang, d in final["languages"].items():
    print(lang); [print(f"   {k:12s} KSR {v['ksr5']:6.2f}  {v.get('minus_baseline_ci95', '')}") for k, v in sorted(d.items())]
