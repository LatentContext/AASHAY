"""Next-word language-model adapters for lm_rerank.py (Phase D2/D3): BLOOM-560m + LoRA, continued training on the enlarged corpora, then AAC adaptation.
Format is exactly what lm_rerank.py scores with:  [BOS] + tokens(normalised sentence), loss on every token after BOS, no EOS, so the adapters are drop-in (r=64, alpha=2r).
Stage 1 (--langs hi,mr,gu   or   --langs en): time-budgeted, mixed sources (AAC / conversational / general), the last --aac-final-frac of the time AAC-only at a lower rate.
Stage 2 (--aac-only --langs hi): epochs over that language's AAC train text only, early stopping on its AAC dev per-character perplexity (the metric of exp_step2.py).
Eval only (--eval-only --adapter X|none): per-character perplexity on AAC dev/test for pretrained BLOOM or any adapter, e.g. the shipped lm_adapters/*.pt on the CPU.
  python3 train_lm.py --out ckpt/lm_indic_s1 --langs hi,mr,gu --minutes 180 [--init X.pt] [--resume]
  python3 train_lm.py --out ckpt/lm_hi_s2 --init ckpt/lm_indic_s1/last.pt --aac-only --langs hi --epochs 3 --lr 1e-4 --tok-budget 700
  python3 train_lm.py --eval-only --adapter ../../indic-generative-aac/backend/lm_adapters/hi.pt --langs hi --device cpu"""
import argparse, json, math, os, queue, random, re, signal, sys, threading, time
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "indic-generative-aac", "backend"))
from lora import add_lora, lora_state, lora_params
import predictor_v2 as P2
COR = os.path.join(HERE, "..", "data", "corpora")
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=""); ap.add_argument("--langs", default="hi,mr,gu"); ap.add_argument("--init", default=""); ap.add_argument("--adapter", default=""); ap.add_argument("--resume", action="store_true")
ap.add_argument("--eval-only", action="store_true"); ap.add_argument("--aac-only", action="store_true"); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--model", default="bigscience/bloom-560m")
ap.add_argument("--device", default="cuda"); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--min-lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=200); ap.add_argument("--minutes", type=float, default=120); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--tok-budget", type=int, default=3000)
ap.add_argument("--pool", type=int, default=4096); ap.add_argument("--ce-chunk", type=int, default=512); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--save-minutes", type=float, default=10); ap.add_argument("--export-minutes", type=float, default=60)
ap.add_argument("--aac-final-frac", type=float, default=0.0); ap.add_argument("--w-mt", type=float, default=0.10, help="share of stage-1 text from aac_mt (NLLB translations of English AAC-style text, when the file exists)"); ap.add_argument("--no-mt", action="store_true", help="stage 2: real AAC text only"); ap.add_argument("--w-aac", type=float, default=0.03, help="share of stage-1 text drawn from the (tiny) AAC train set; more would just memorise it"); ap.add_argument("--max-tokens", type=int, default=64); ap.add_argument("--heldout", type=int, default=400); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--with-test", action="store_true", help="eval-only: also the frozen TEST messages (touch once)")
# opt-in switches of the BLOOM-improvement experiments (aashay/bloom_improve); every default reproduces the behaviour of the earlier runs exactly
ap.add_argument("--bos", default="", help="start token: '' = the tokenizer's own (BLOOM <s>, OPT </s>), 'eos' = its end token, or one literal token such as '</s>'"); ap.add_argument("--lora-dropout", type=float, default=0.0)
ap.add_argument("--weight-decay", type=float, default=0.0); ap.add_argument("--eval-steps", type=int, default=0, help="stage 2: also evaluate on dev every N steps and keep the best state (default: only at the end of an epoch)")
ap.add_argument("--case", choices=["lower", "auto"], default="lower", help="auto: the baseline's automatic casing (first letter, I-forms) of every English training and evaluation sentence")
ap.add_argument("--aac-name", default="aac_train", help="file of the AAC training text in data/corpora/<lang>/ (English: aac_train_whole = whole messages, as evaluated; aac_train = split into sentences)")
ap.add_argument("--include-dev", action="store_true", help="final fits: the dev messages join the AAC training text (only the test messages stay blocked); dev perplexity in the log is then not a held-out number"); ap.add_argument("--synth-name", default="", help="stage 2: extra training text data/corpora/<lang>/<name>.txt (synthetic messages of a teacher model), once per epoch, after the real text"); ap.add_argument("--real-reps", type=int, default=2, help="stage 2: how many times the real AAC text enters each epoch (default 2)"); ap.add_argument("--stop-after", type=int, default=0, help="stage 2: take the adapter at the end of this epoch as the final one and exit (final fits on train+dev, where dev cannot choose the epoch); the learning-rate schedule still spans --epochs"); ap.add_argument("--weights", default="", help="local directory with fine-tuned weights of --model (tokenizer from --model), e.g. the baseline authors' OPT-350m"); ap.add_argument("--eval-max-tokens", type=int, default=160, help="evaluation scores sentences up to this many tokens (OPT needs more for Indic text)"); a = ap.parse_args()
LANGS = a.langs.split(","); DEV = torch.device(a.device); torch.manual_seed(a.seed)
if a.smoke: a.heldout = 8
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
norm = lambda s, lang: " ".join(P2.words_of(s, lang))
def rd(lang, name):
    p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

# ------------------------------------------------------------------------------------------------------------------ data
tok = AutoTokenizer.from_pretrained(a.model); BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
if a.bos == "eos": BOS = tok.eos_token_id
elif a.bos:
    _ids = tok(a.bos, add_special_tokens=False)["input_ids"]; assert len(_ids) == 1, f"--bos {a.bos!r} is {len(_ids)} tokens, need one"; BOS = _ids[0]
PAD = tok.pad_token_id if tok.pad_token_id is not None else BOS
sys.path.insert(0, os.path.join(HERE, "..")); from lm_scoring import lmscore       # the baseline authors' automatic casing, one definition for training and scoring
cased = (lambda t, l: " ".join(lmscore.case_ctx(t.split())) if l == "en" else t) if a.case == "auto" else (lambda t, l: t)
dev_aac = {l: [t for t in (norm(x, l) for x in rd(l, "dev")) if t] for l in LANGS}; test_aac = {l: [t for t in (norm(x, l) for x in rd(l, "test")) if t] for l in LANGS}
if a.smoke: dev_aac = {l: v[:6] for l, v in dev_aac.items()}; test_aac = {l: v[:6] for l, v in test_aac.items()}
dev_aac = {l: [cased(t, l) for t in v] for l, v in dev_aac.items()}; test_aac = {l: [cased(t, l) for t in v] for l, v in test_aac.items()}
budget = [a.tok_budget]; stop = threading.Event(); STOP = [False]
def collate(seqs):
    L = max(map(len, seqs)); n = len(seqs); ids = torch.full((n, L), PAD, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long); lab = torch.full((n, L), -100, dtype=torch.long)
    for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, 1:len(s)] = torch.tensor(s[1:])           # BOS is context only
    return ids, att, lab
def encode(texts, limit=None): return [s for s in ([BOS] + ids for ids in tok(texts, add_special_tokens=False)["input_ids"]) if len(s) <= (limit or a.max_tokens)]
def batches_of(seqs, rng, shuffle=True):
    seqs = sorted(seqs, key=len); out = []; cur = []
    for s in seqs:
        if cur and (len(cur) + 1) * len(s) > budget[0]: out.append(cur); cur = []
        cur.append(s)
    if cur: out.append(cur)
    if shuffle: rng.shuffle(out)
    return out
class Pools:
    """training sentences per language and source; dev/test sentences and a seeded held-out slice of conversational text are removed"""
    def __init__(self):
        self.p = {}; self.heldout = {}
        for l in LANGS:
            block = (set(test_aac[l]) | {norm(x, l) for x in rd(l, "test")}) if a.include_dev else (set(dev_aac[l]) | set(test_aac[l]) | {norm(x, l) for n in ("dev", "test") for x in rd(l, n)}); r = random.Random(9); self.p[l] = {}
            conv = [t for t in (norm(x, l) for x in rd(l, "conversational")) if t]; r.shuffle(conv); self.heldout[l] = [cased(t, l) for t in conv[:a.heldout] if t not in block]; conv = conv[a.heldout:]
            for src, lines in (("aac_train", [norm(x, l) for x in rd(l, a.aac_name) + (rd(l, "dev") if a.include_dev else [])]), ("aac_mt", [norm(x, l) for x in rd(l, "aac_mt")] if not a.no_mt else []), ("synth", [norm(x, l) for x in rd(l, a.synth_name)] if a.synth_name else []), ("conversational", conv), ("general", [norm(x, l) for x in rd(l, "general")])):
                self.p[l][src] = [t for t in lines if t and t not in block]
            log(f"[data] {l}: " + " ".join(f"{k}={len(v)}" for k, v in self.p[l].items()) + f" heldout={len(self.heldout[l])}")
    def draw(self, rng, weights):
        l = rng.choice(LANGS); srcs = [(s, w) for s, w in weights.items() if self.p[l].get(s)]
        s = rng.choices([x for x, _ in srcs], [w for _, w in srcs])[0]; return cased(norm_text(rng.choice(self.p[l][s])), l)
norm_text = lambda t: t
W_MAIN = {"aac_train": a.w_aac, "aac_mt": a.w_mt, "conversational": 0.55 * (1 - a.w_aac - a.w_mt), "general": 0.45 * (1 - a.w_aac - a.w_mt)}; W_FINAL = {"aac_train": 1.0}
phase_final = [False]
class Feeder:
    def __init__(self, pools, start_step):
        self.q = queue.Queue(maxsize=8)
        for t in range(a.threads): threading.Thread(target=self.run, args=(pools, a.seed * 100003 + start_step * 31 + t), daemon=True).start()
    def run(self, pools, seed):
        rng = random.Random(seed)
        while not stop.is_set():
            w = W_FINAL if phase_final[0] else W_MAIN
            for b in batches_of(encode([pools.draw(rng, w) for _ in range(a.pool)]), rng):
                while not stop.is_set():
                    try: self.q.put(collate(b), timeout=1); break
                    except queue.Full: pass
    def get(self): return self.q.get()

# ------------------------------------------------------------------------------------------------------------------ model
log("loading", a.model, "on", a.device); m = AutoModelForCausalLM.from_pretrained(a.weights or a.model, torch_dtype=torch.float32).to(DEV); m.requires_grad_(False)
def expand(state, r_new):
    out = {}
    for k, v in state.items():
        v = v.float()
        if k.endswith(".A") and v.shape[1] < r_new: v = torch.cat([v, torch.randn(v.shape[0], r_new - v.shape[1]) * 0.01], 1)
        elif k.endswith(".B") and v.shape[0] < r_new: v = torch.cat([v, torch.zeros(r_new - v.shape[0], v.shape[1])], 0)
        out[k] = v
    return out
def load_lora(path):
    s = torch.load(path, map_location="cpu"); return (s["lora"] if "lora" in s else s), s
def _ce_sum(head, hc, yc): return F.cross_entropy(head(hc).float(), yc, reduction="sum")
def seq_loss(ids, att, lab, train):
    h = m.base_model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]; y = lab[:, 1:]; mk = y != -100; hs, yy = h[mk], y[mk]; tot = 0.0      # base_model = m.transformer for BLOOM, m.model for OPT
    for i in range(0, yy.numel(), a.ce_chunk):
        tot = tot + (checkpoint(_ce_sum, m.lm_head, hs[i:i + a.ce_chunk], yy[i:i + a.ce_chunk], use_reentrant=False) if train else _ce_sum(m.lm_head, hs[i:i + a.ce_chunk], yy[i:i + a.ce_chunk]))
    return tot, yy.numel()
@torch.no_grad()
def eval_texts(texts):
    """-> (per-character perplexity, per-token loss); same definition as exp_step2.char_ppl_lm: exp(-sum log p / total characters)"""
    m.eval(); rng = random.Random(0); tot = cnt = 0; keep = [t for t, e in zip(texts, tok(texts, add_special_tokens=False)["input_ids"]) if len(e) + 1 <= a.eval_max_tokens]
    for b in batches_of(encode(keep, a.eval_max_tokens), rng, shuffle=False):
        ids, att, lab = (x.to(DEV) for x in collate(b)); l, n = seq_loss(ids, att, lab, False); tot += l.item(); cnt += n
    m.train(); chars = sum(len(t) for t in keep); return math.exp(tot / max(chars, 1)), tot / max(cnt, 1)       # nothing is silently dropped: characters counted only for scored text
def report(tag, sets):
    return {l: tuple(round(x, 4) for x in eval_texts(v)) for l, v in sets.items() if v}

if a.eval_only:
    if a.adapter and a.adapter != "none":
        lo, _ = load_lora(a.adapter); r = next(v.shape[1] for k, v in lo.items() if k.endswith(".A")); add_lora(m, r, 2 * r); m.load_state_dict({k: v.float() for k, v in lo.items()}, strict=False)
    out = {"adapter": a.adapter or "none", "dev_char_ppl_tok_loss": report("dev", dev_aac), "test_char_ppl_tok_loss": report("test", test_aac) if a.with_test else None}; print(json.dumps(out, ensure_ascii=False)); sys.exit(0)

os.makedirs(a.out, exist_ok=True); n_mod = add_lora(m, a.rank, 2 * a.rank, a.lora_dropout); params = lora_params(m); log(f"lora modules {n_mod}, rank {a.rank}, trainable {sum(p.numel() for p in params)/1e6:.1f}M")
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.98), weight_decay=a.weight_decay); step, t_used, warm0 = 0, 0.0, 0; best = {"dev": 9e9}; ck = os.path.join(a.out, "last.pt")
if a.resume and os.path.exists(ck):
    lo, s = load_lora(ck); m.load_state_dict(expand(lo, a.rank), strict=False); opt.load_state_dict(s["opt"]); step, t_used, warm0 = s["step"], s["t_used"], s["step"]; best = s.get("best", best); budget[0] = min(budget[0], s.get("tok_budget", budget[0]))
    log(f"resumed at step {step}, {t_used/60:.1f} min used")
elif a.init:
    lo, s = load_lora(a.init); m.load_state_dict(expand(lo, a.rank), strict=False); log(f"warm start from {a.init}")
def save(): torch.save({"lora": lora_state(m), "opt": opt.state_dict(), "step": step, "t_used": t_used, "rank": a.rank, "model": a.model, "best": best, "tok_budget": budget[0], "langs": LANGS}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
def export(name): torch.save({k: v.half() for k, v in lora_state(m).items()}, os.path.join(a.out, name))
def evaluate(tag):
    d = report("dev", dev_aac); h = report("heldout", pools.heldout) if not a.aac_only else {}; mean_dev = sum(v[0] for v in d.values()) / len(d)
    log(f"  [{tag}] AAC dev char-ppl/tok-loss {d} | held-out conversational {h} | mean dev char-ppl {mean_dev:.4f} (best {min(best['dev'], mean_dev):.4f})")
    if mean_dev < best["dev"]: best["dev"] = mean_dev; export("best_dev.pt"); log("  new best dev -> best_dev.pt")
    return mean_dev
signal.signal(signal.SIGTERM, lambda *_: (STOP.__setitem__(0, True), log("signal: finishing step, saving, exiting"))); signal.signal(signal.SIGINT, lambda *_: STOP.__setitem__(0, True))
pools = Pools(); log(f"dev sets {[ (l, len(v)) for l, v in dev_aac.items()]}"); evaluate("start"); m.train()

if a.aac_only:                                                    # ---------------- stage 2: epochs over AAC text, early stopping on dev char-ppl
    ooms = 0; rng = random.Random(a.seed); texts = [cased(t, l) for l in LANGS for t in a.real_reps * pools.p[l]["aac_train"] + pools.p[l].get("aac_mt", []) + pools.p[l].get("synth", [])]; best_ep = (9e9, 0); step = 0; t0 = time.time()   # real AAC twice per epoch + the translations once
    log(f"stage 2 texts per epoch: {len(texts)} (real AAC x2 + aac_mt)")
    total = a.epochs * len(batches_of(encode(texts), rng, False))
    for ep in range(1, a.epochs + 1):
        for b in batches_of(encode(texts), rng):
            ids, att, lab = (x.to(DEV) for x in collate(b)); frac = step / max(total, 1)
            for g in opt.param_groups: g["lr"] = (a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac))) * min(1.0, (step + 1) / 20)
            try:
                l, n = seq_loss(ids, att, lab, True); opt.zero_grad(set_to_none=True); (l / n).backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); budget[0] = int(budget[0] * 0.85); ooms += 1; log(f"  out of memory #{ooms} at step {step}: token budget now {budget[0]}")
                if ooms > 60: raise RuntimeError("too many out-of-memory events: the card is shared with other jobs; run again when it is free")
                continue
            step += 1
            if step % 25 == 0: log(f"  epoch {ep} step {step}/{total} loss {l.item()/n:.4f} lr {opt.param_groups[0]['lr']:.2e}")
            if a.eval_steps and step % a.eval_steps == 0:
                d = evaluate(f"step {step}")
                if d < best_ep[0]: best_ep = (d, f"step {step}"); export("adapter_final.pt")
            if a.max_steps and step >= a.max_steps: break                      # smoke tests only
        t_used = time.time() - t0; d = evaluate(f"epoch {ep}")
        if d < best_ep[0]: best_ep = (d, ep); export("adapter_final.pt")
        if a.stop_after and ep == a.stop_after: export("adapter_final.pt"); log(f"stop after epoch {ep}: adapter_final.pt = the state at the end of epoch {ep} (no dev selection)"); save(); sys.exit(0)
        if a.max_steps and step >= a.max_steps: break
    log(f"best epoch {best_ep[1]} dev char-ppl {best_ep[0]:.4f} -> adapter_final.pt"); save(); sys.exit(0)

feeder = Feeder(pools, step); m.train(); t0 = time.time() - t_used; last_save = last_export = time.time(); tstart = time.time(); s_start = step; win = {"loss": 0.0, "tok": 0, "real": 0, "pad": 0, "n": 0}; ooms = 0
def lr_at(s, t):
    warm = min(1.0, (s - warm0 + 1) / a.warmup) if a.warmup else 1.0; frac = min(t / (a.minutes * 60), 1.0)
    return (a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac))) * warm * (0.5 if phase_final[0] else 1.0)
log(f"stage 1: langs {LANGS}, {a.minutes} min, token budget {budget[0]}")
while True:
    if not phase_final[0] and t_used >= a.minutes * 60 * (1 - a.aac_final_frac): phase_final[0] = True; log("--- final phase: AAC text only, lower rate ---")
    ids, att, lab = feeder.get()
    for g in opt.param_groups: g["lr"] = lr_at(step, t_used)
    try:
        ids, att, lab = ids.to(DEV), att.to(DEV), lab.to(DEV); l, n = seq_loss(ids, att, lab, True); opt.zero_grad(set_to_none=True); (l / n).backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    except torch.cuda.OutOfMemoryError:
        ooms += 1; opt.zero_grad(set_to_none=True); del ids, att, lab; torch.cuda.empty_cache(); budget[0] = int(budget[0] * 0.88); log(f"CUDA OOM #{ooms}: batch skipped, token budget -> {budget[0]}")
        if budget[0] < 700: save(); sys.exit(3)
        continue
    step += 1; t_used = time.time() - t0; win["loss"] += l.item(); win["tok"] += n; win["n"] += 1; win["real"] += int(att.sum()); win["pad"] += ids.numel()
    if step % 50 == 0:
        el = time.time() - tstart; log(f"step {step} loss {win['loss']/win['tok']:.4f} lr {opt.param_groups[0]['lr']:.2e} tok/s {win['real']/max(el,1e-9):.0f} real/padded {win['real']/win['pad']:.3f} budget {budget[0]} gnorm {float(gn):.2f} elapsed {t_used/60:.1f}m")
        win = {"loss": 0.0, "tok": 0, "real": 0, "pad": 0, "n": 0}; tstart = time.time()
    if a.eval_every and step % a.eval_every == 0: evaluate(f"step {step}")
    if time.time() - last_save > a.save_minutes * 60: save(); last_save = time.time()
    if time.time() - last_export > a.export_minutes * 60: export(f"adapter_step{step}.pt"); last_export = time.time()
    if STOP[0] or t_used / 60 >= a.minutes or (a.max_steps and step - s_start >= a.max_steps): break
stop.set(); evaluate("final"); export("adapter_final.pt"); save(); log("saved", ck, "| finished" if not STOP[0] else "| stopped by signal"); sys.exit(0)
