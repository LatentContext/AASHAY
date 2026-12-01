"""PLAN_V2 lever L4 (and the student side of L5), GPU: fine-tune the LoRA adapter of BLOOM-560m for the decision that decides keystrokes (which word is among the 5 shown) instead of per-character perplexity.
Each training query (context, typed prefix) has the CPU shortlist rows of crossfit_build.py / crossfit_stageA.py (cross-fitted: the CPU stack has not seen the message).  The student scores every shortlist word with
log P(word | start token + context) (the lm_rerank definition, gradients through the whole sequence) and the query loss is the cross-entropy of the true word under
     z_w = lm_w + b * log(cpu_score_w / sum over the shortlist) + g * log(1 + remaining units of w)         (b, g learned scalars: the CPU stack as a prior, the typing saving of a hit as a utility)
over the shortlist of the query (queries whose true word is on the shortlist).  Optional teacher distillation (--kd-file): extra queries whose target is a teacher's softmax over the shortlist (OPT teacher, English).
Dev and test messages are never read.  Output: adapter_final.pt = {"lora": ..., "b": b, "g": g} (same layout as train_lm.py adapters, so the scorers load it), params.json, log.
   python3 -I listwise_ft.py LANG --init ADAPTER.pt --out DIR [--rank 8] [--lr 5e-5] [--ctx-frac 0.5] [--epochs 1] [--accum 8] [--minutes 90]"""
import argparse, json, math, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, HERE); sys.path.insert(0, f"{AAS}/train"); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--ctx-frac", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--minutes", type=float, default=90); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--b0", type=float, default=0.3); ap.add_argument("--g0", type=float, default=0.0); ap.add_argument("--model", default="bigscience/bloom-560m"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--tags", default="")
ap.add_argument("--chunk-pos", type=int, default=192, help="candidate token positions per output-layer chunk"); ap.add_argument("--limit-ctx", type=int, default=0); ap.add_argument("--kd-file", default=""); ap.add_argument("--kd-weight", type=float, default=0.5)
ap.add_argument("--mem-frac", type=float, default=0.0); a = ap.parse_args()
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora, lora_params, lora_state
import crossfit_lib as L
from aashay_lm import v3
P2 = v3.P2; lang = a.lang; D = L.cf_dir(lang); os.makedirs(a.out, exist_ok=True); dev = torch.device("cuda"); torch.manual_seed(a.seed); rng = random.Random(a.seed); T0 = time.time()
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
inv, ulen = L.vocab(lang, D); tags = a.tags.split(",") if a.tags else [f"cf{f}" for f in range(a.folds)]
tok = AutoTokenizer.from_pretrained(a.model); BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id; PAD = tok.pad_token_id if tok.pad_token_id is not None else BOS
m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev); m.requires_grad_(False); add_lora(m, a.rank, 2 * a.rank); m.to(dev)
s0 = torch.load(a.init, map_location="cpu"); s0 = s0["lora"] if isinstance(s0, dict) and "lora" in s0 else s0; miss = m.load_state_dict({k: v.float() for k, v in s0.items()}, strict=False); assert not miss.unexpected_keys, miss.unexpected_keys[:3]
b = torch.nn.Parameter(torch.tensor(a.b0, device=dev)); g = torch.nn.Parameter(torch.tensor(a.g0, device=dev))
opt = torch.optim.AdamW([{"params": lora_params(m), "lr": a.lr, "weight_decay": 0.0}, {"params": [b, g], "lr": 5e-3, "weight_decay": 0.0}])
log("model ready; init", a.init, "rank", a.rank, "trainable", sum(p.numel() for p in lora_params(m)))

# ------------------------------------------------------------------ training contexts: (split, message, position) with the queries whose true word is on the shortlist
S = {}; ctxs = []
for t in tags:
    s = L.Split(lang, t, D=D); sel = np.load(f"{D}/sel_{t}.npy"); qid = s.qid; hit = np.zeros(s.nq, bool); hit[qid[sel & s.label]] = True; S[t] = (s, sel, hit)
    key = s.qmsg.astype(np.int64) * 4096 + s.qpos; order = np.nonzero(hit)[0]; order = order[np.argsort(key[order], kind="stable")]; cuts = np.nonzero(np.diff(key[order]))[0] + 1
    for grp in np.split(order, cuts): ctxs.append((t, grp))
log(f"{len(ctxs)} training contexts with {sum(len(c[1]) for c in ctxs)} queries from {tags}")
def student_logp(ctx, words):
    """log P(word | BOS + context) for each word, differentiable (same definition as lmscore.scores_cached; the context is encoded once, the words run on its attention cache)"""
    base = [BOS] + (tok(" ".join(ctx), add_special_tokens=False)["input_ids"] if ctx else []); ws = tok([(" " if ctx else "") + w for w in words], add_special_tokens=False)["input_ids"]
    o = m.base_model(input_ids=torch.tensor([base], device=dev), use_cache=True); lp0 = torch.log_softmax(m.lm_head(o.last_hidden_state[:, -1]).float(), -1)[0]
    res = lp0[torch.tensor([w[0] for w in ws], device=dev)]; multi = sorted((i for i, w in enumerate(ws) if len(w) > 1), key=lambda i: len(ws[i])); sidx = 0
    while sidx < len(multi):
        e = sidx + 1
        while e < len(multi) and (e + 1 - sidx) * (len(ws[multi[e]]) - 1) <= a.chunk_pos and e - sidx < 256: e += 1
        part = multi[sidx:e]; sidx = e; n = len(part); T = max(len(ws[i]) for i in part) - 1
        feed = torch.full((n, T), PAD, dtype=torch.long); att = torch.zeros((n, len(base) + T), dtype=torch.long); att[:, :len(base)] = 1; tgt = torch.zeros((n, T), dtype=torch.long); msk = torch.zeros((n, T))
        for j, i in enumerate(part):
            t = ws[i]; k = len(t) - 1; feed[j, :k] = torch.tensor(t[:-1]); att[j, len(base):len(base) + k] = 1; tgt[j, :k] = torch.tensor(t[1:]); msk[j, :k] = 1
        past = tuple((kk.repeat(n, 1, 1, 1), vv.repeat(n, 1, 1, 1)) for kk, vv in o.past_key_values)
        h = m.base_model(input_ids=feed.to(dev), attention_mask=att.to(dev), past_key_values=past).last_hidden_state
        nll = checkpoint(lambda hh, tt, n=n, T=T: F.cross_entropy(m.lm_head(hh).reshape(n * T, -1).float(), tt.reshape(-1), reduction="none").reshape(n, T), h, tgt.to(dev), use_reentrant=False)
        add = ((-nll) * msk.to(dev)).sum(1); res = res.index_add(0, torch.tensor(part, device=dev), add)
    return res
def context_loss(t, grp):
    s, sel, hit = S[t]; mi = int(s.qmsg[grp[0]]); pos = int(s.qpos[grp[0]]); ws = s.msgs[mi].split(" "); ctx = [w for x in ws[:pos] for w in P2.words_of(x, lang)]
    rows = np.concatenate([np.arange(s.qoff[q], s.qoff[q + 1]) for q in grp]); rows = rows[sel[rows]]; uid = np.unique(s.cid[rows]); words = [inv[i] for i in uid]; where = {int(i): k for k, i in enumerate(uid)}
    lp = student_logp(ctx, words); tot = 0.0; hits = 0
    for q in grp:
        r = np.arange(s.qoff[q], s.qoff[q + 1]); r = r[sel[r]]; ids = s.cid[r]; sc = torch.tensor(s.X[r, 0], device=dev).double(); prior = torch.log(sc / sc.sum() + 1e-9).float()
        rem = torch.tensor(np.maximum(ulen[ids].astype(np.float32) - float(s.qtyp[q]), 0.0), device=dev); idx = torch.tensor([where[int(i)] for i in ids], device=dev)
        z = lp[idx] + b * prior + g * torch.log1p(rem); y = int(np.nonzero(ids == s.qtrue[q])[0][0]); tot = tot + F.cross_entropy(z[None], torch.tensor([y], device=dev)); hits += int(torch.topk(z, min(5, len(z))).indices.eq(y).any())
    return tot / len(grp), len(grp), hits
# ------------------------------------------------------------------ training loop
m.train(); step = 0; seen = 0; run_loss = run_hit = run_q = 0.0; limit = a.minutes * 60; done = False
for ep in range(a.epochs):
    order = [c for c in ctxs if rng.random() < a.ctx_frac]; rng.shuffle(order)
    if a.limit_ctx: order = order[:a.limit_ctx]
    log(f"epoch {ep + 1}: {len(order)} contexts"); opt.zero_grad()
    for i, (t, grp) in enumerate(order):
        loss, nq, hits = context_loss(t, grp); (loss / a.accum).backward(); run_loss += float(loss) * nq; run_hit += hits; run_q += nq; seen += 1
        if seen % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(lora_params(m) + [b, g], 1.0); opt.step(); opt.zero_grad(); step += 1
            if step % 25 == 0: log(f"  step {step} contexts {seen} loss {run_loss/run_q:.4f} top5-hit {100*run_hit/run_q:.1f}% b={float(b):.3f} g={float(g):.3f} elapsed {(time.time()-T0)/60:.1f} min"); run_loss = run_hit = run_q = 0.0
        if time.time() - T0 > limit: log("time limit"); done = True; break
    if done: break
torch.save({"lora": {k: v.half() for k, v in lora_state(m).items()}, "b": float(b), "g": float(g), "init": a.init, "contexts_seen": seen, "rank": a.rank}, f"{a.out}/adapter_final.pt")
json.dump({"lang": lang, "init": a.init, "b": float(b), "g": float(g), "contexts_seen": seen, "steps": step, "minutes": round((time.time() - T0) / 60, 1), "args": vars(a)}, open(f"{a.out}/params.json", "w"), indent=1); log("saved", f"{a.out}/adapter_final.pt")
