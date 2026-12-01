"""Phase J, run 2 ("real training"): BLOOM-560m + LoRA jumble solver, all four languages in one adapter, built from what run 1 measured:
  * run 1 wasted 57 % of every step on padding (random batches of 16: only 43 % real tokens)  ->  length-bucketed batches under a TOKEN BUDGET
    (97 % real tokens) and the freed VRAM goes into real tokens, with the vocabulary loss computed in checkpointed chunks;
  * run 1 trained on a file that was 40-55 % "hard" long sentences and only 68k English items  ->  jumbles are generated on the fly (fresh shuffle every
    time, equal languages, AAC-like tier mix, dev/test sentences blocked), see jumble/sampler.py;
  * warm start from run 1 (LoRA r=32 -> r=64 by function-preserving expansion), time-based cosine learning rate, graceful SIGTERM (saves and exits),
    out-of-memory self-healing (skip the batch, shrink the token budget), best/last/export checkpoints, dev loss AND greedy exact-match during training.
  python3 train_jumble2.py --out ckpt/jumble_v2 --init ckpt/jumble_v1/last.pt --minutes 420 --resume"""
import argparse, json, math, os, queue, random, signal, sys, threading, time
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "jumble"))
from lora import add_lora, lora_state, lora_params
import sampler as SM
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--init", default=""); ap.add_argument("--resume", action="store_true"); ap.add_argument("--model", default="bigscience/bloom-560m")
ap.add_argument("--device", default="cuda"); ap.add_argument("--rank", type=int, default=64); ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--min-lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=300); ap.add_argument("--minutes", type=float, default=420); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--tok-budget", type=int, default=3000, help="padded tokens per step (sequences x longest); VRAM is the limit"); ap.add_argument("--pool", type=int, default=3072)
ap.add_argument("--ce-chunk", type=int, default=384); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--gen-every", type=int, default=2000); ap.add_argument("--dev-per-lang", type=int, default=250); ap.add_argument("--gen-per-lang", type=int, default=80)
ap.add_argument("--save-minutes", type=float, default=10); ap.add_argument("--export-minutes", type=float, default=60); ap.add_argument("--general-cap", type=int, default=0)
ap.add_argument("--en-src-w", default="", help="English source weights, e.g. aac_train:0.05,conversational:0.25,general:0.70 (the general tier is the 300k Tatoeba sentences)"); ap.add_argument("--w-mt", type=float, default=0.0, help="relative weight of aac_mt (NLLB translations of English AAC-style text) as a jumble source; 0 = off"); ap.add_argument("--identity-p", type=float, default=0.0, help="share of training inputs that are already in the right order"); ap.add_argument("--near-p", type=float, default=0.0, help="share of training inputs that are 1-3 adjacent swaps from the right order"); ap.add_argument("--lora-dropout", type=float, default=0.0, help="dropout on the LoRA branch input (training only; no new parameters)"); ap.add_argument("--lang-w", default="", help="language sampling weights, e.g. en:0.08,hi:0.30,mr:0.31,gu:0.31 (default: equal)"); ap.add_argument("--en-aac-w", type=float, default=None, help="weight of the English AAC train sentences as a source (default 0.20; they are only 3.1k sentences and get memorised)"); ap.add_argument("--max-len", type=int, default=200); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
if a.smoke: a.dev_per_lang, a.gen_per_lang, a.pool = 4, 2, 64
os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); DEV = torch.device(a.device)
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)

# ------------------------------------------------------------------------------------------------------------------ tokenizer / data
tok = AutoTokenizer.from_pretrained(a.model); EOS = tok.eos_token_id; PAD = tok.pad_token_id if tok.pad_token_id is not None else EOS
def prompt(lang, jumbled): return f"{lang}\nJumbled: {' / '.join(jumbled)}\nCorrect:"
budget = [a.tok_budget]; stop = threading.Event(); STOP_SIGNAL = [False]
def collate(items):
    L = max(len(x[0]) for x in items); n = len(items)
    ids = torch.full((n, L), EOS, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long); lab = torch.full((n, L), -100, dtype=torch.long)
    for i, (seq, plen) in enumerate(items):
        ids[i, :len(seq)] = torch.tensor(seq); att[i, :len(seq)] = 1; lab[i, plen:len(seq)] = torch.tensor(seq[plen:])
    return ids, att, lab
def encode(rows):
    P = tok([prompt(r["lang"], r["jumbled"]) for r in rows])["input_ids"]; T = tok([" " + r["text"] for r in rows])["input_ids"]
    return [(p + t + [EOS], len(p)) for p, t in zip(P, T) if len(p) + len(t) + 1 <= a.max_len]
def batches_of(items, rng, shuffle=True):
    """sort by length, cut into batches whose PADDED size (n x longest) fits the token budget, shuffle the batch order"""
    items = sorted(items, key=lambda x: len(x[0])); out = []; cur = []
    for it in items:
        if cur and (len(cur) + 1) * len(it[0]) > budget[0]: out.append(cur); cur = []
        cur.append(it)
    if cur: out.append(cur)
    if shuffle: rng.shuffle(out)
    return out
class Feeder:
    def __init__(self, sampler, start_step):
        self.q = queue.Queue(maxsize=8); self.sampler = sampler
        for t in range(a.threads): threading.Thread(target=self.run, args=(t, a.seed * 100003 + start_step * 31 + t), daemon=True).start()
    def run(self, tid, seed):
        rng = random.Random(seed)
        while not stop.is_set():
            rows = [self.sampler.sample(rng) for _ in range(a.pool)]
            for b in batches_of(encode(rows), rng):
                while not stop.is_set():
                    try: self.q.put(collate(b), timeout=1); break
                    except queue.Full: pass
    def get(self): return self.q.get()
def dev_rows():
    rng = random.Random(3); loss_rows, gen_rows = [], []
    for lang in SM.LANGS:
        rs = [json.loads(l) for l in open(os.path.join(HERE, "..", "jumble", "data", f"{lang}_dev.jsonl"), encoding="utf-8")]; rng.shuffle(rs)
        loss_rows += rs[:a.dev_per_lang]; gen_rows += rs[:a.gen_per_lang]
    return loss_rows, gen_rows

# ------------------------------------------------------------------------------------------------------------------ model
log("loading", a.model, "on", a.device)
m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(DEV); m.requires_grad_(False)
n_mod = add_lora(m, a.rank, 2 * a.rank, a.lora_dropout); params = lora_params(m)
log(f"lora modules {n_mod}, rank {a.rank}, trainable {sum(p.numel() for p in params)/1e6:.1f}M")
def expand(state, r_new):
    """function-preserving rank growth: new A columns random-small, new B rows zero (delta W unchanged)"""
    out = {}
    for k, v in state.items():
        if k.endswith(".A") and v.shape[1] < r_new: v = torch.cat([v, torch.randn(v.shape[0], r_new - v.shape[1]) * 0.01], 1)
        elif k.endswith(".B") and v.shape[0] < r_new: v = torch.cat([v, torch.zeros(r_new - v.shape[0], v.shape[1])], 0)
        out[k] = v
    return out
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0)
step, t_used, best_em, best_dev = 0, 0.0, -1.0, 9e9; ck = os.path.join(a.out, "last.pt"); warm0 = 0
if a.resume and os.path.exists(ck):
    s = torch.load(ck, map_location="cpu"); m.load_state_dict(expand(s["lora"], a.rank), strict=False); opt.load_state_dict(s["opt"])
    step, t_used, best_em, best_dev = s["step"], s["t_used"], s.get("best_em", -1.0), s.get("best_dev", 9e9); budget[0] = min(budget[0], s.get("tok_budget", budget[0])); warm0 = step
    log(f"resumed run-2 checkpoint at step {step}, {t_used/60:.1f} min used, token budget {budget[0]}")
elif a.init:
    s = torch.load(a.init, map_location="cpu"); r0 = next(iter(v.shape[1] for k, v in s["lora"].items() if k.endswith(".A")))
    m.load_state_dict(expand(s["lora"], a.rank), strict=False); log(f"warm start from {a.init} (rank {r0} -> {a.rank}, source step {s.get('step')})")
def save(final=False):
    torch.save({"lora": lora_state(m), "opt": opt.state_dict(), "step": step, "t_used": t_used, "rank": a.rank, "model": a.model, "best_em": best_em, "best_dev": best_dev,
                "tok_budget": budget[0]}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
def export(name):
    torch.save({k: v.half() for k, v in lora_state(m).items()}, os.path.join(a.out, name))

# ------------------------------------------------------------------------------------------------------------------ loss / eval
def _ce_sum(head, hc, yc): return F.cross_entropy(head(hc).float(), yc, reduction="sum")
def batch_loss(ids, att, lab, train=True):
    h = m.transformer(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]; y = lab[:, 1:]; mk = y != -100; hs, yy = h[mk], y[mk]; tot = 0.0
    for i in range(0, yy.numel(), a.ce_chunk):
        tot = tot + (checkpoint(_ce_sum, m.lm_head, hs[i:i + a.ce_chunk], yy[i:i + a.ce_chunk], use_reentrant=False) if train else _ce_sum(m.lm_head, hs[i:i + a.ce_chunk], yy[i:i + a.ce_chunk]))
    return tot / yy.numel(), yy.numel()
@torch.no_grad()
def dev_loss(rows):
    m.eval(); rng = random.Random(0); per = {}; tot = cnt = 0
    for lang in SM.LANGS:
        L = c = 0
        for b in batches_of(encode([r for r in rows if r["lang"] == lang]), rng, shuffle=False):
            ids, att, lab = (x.to(DEV) for x in collate(b)); l, n = batch_loss(ids, att, lab, train=False); L += l.item() * n; c += n
        per[lang] = L / max(c, 1); tot += L; cnt += c
    m.train(); return tot / max(cnt, 1), per
@torch.no_grad()
def greedy(prompts, max_new=110, bs=48):
    """own greedy decoder with KV cache: the vocabulary layer is applied to the LAST position only (generate() would build [batch x length x 250k] logits)"""
    outs = []
    for i in range(0, len(prompts), bs):
        P = prompts[i:i + bs]; B = len(P); L = max(map(len, P)); ids = torch.full((B, L), PAD, dtype=torch.long); att = torch.zeros((B, L), dtype=torch.long)
        for j, p in enumerate(P): ids[j, L - len(p):] = torch.tensor(p); att[j, L - len(p):] = 1
        ids, att = ids.to(DEV), att.to(DEV); o = m.transformer(input_ids=ids, attention_mask=att, use_cache=True); past, h = o.past_key_values, o.last_hidden_state[:, -1]
        gen = [[] for _ in range(B)]; done = torch.zeros(B, dtype=torch.bool, device=DEV)
        for _ in range(max_new):
            nxt = m.lm_head(h).argmax(-1); nl = nxt.tolist()
            for j in range(B):
                if not done[j]: gen[j].append(nl[j])
            done |= nxt == EOS
            if done.all(): break
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=DEV)], 1)
            o = m.transformer(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True); past, h = o.past_key_values, o.last_hidden_state[:, -1]
        outs += [g[:-1] if g and g[-1] == EOS else g for g in gen]
    return outs
def gen_em(rows):
    m.eval(); P = [tok(prompt(r["lang"], r["jumbled"]))["input_ids"] for r in rows]; outs = greedy(P); m.train(); em = {}; viol = n = 0
    for r, o in zip(rows, outs):
        pred = tok.decode(o, skip_special_tokens=True).strip().split(); gold = r["text"].split(); ok = pred == gold
        for k in (r["lang"], r["tier"], "all"): e = em.setdefault(k, [0, 0]); e[0] += ok; e[1] += 1
        viol += sorted(pred) != sorted(gold); n += 1
    return {k: round(100 * v[0] / v[1], 1) for k, v in sorted(em.items())}, round(100 * viol / max(n, 1), 1)

# ------------------------------------------------------------------------------------------------------------------ main loop
def on_term(*_): STOP_SIGNAL[0] = True; log("SIGTERM/SIGINT received: finishing the current step, saving, exiting")
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
log("building sampler"); sampler = SM.Sampler(general_cap=a.general_cap, source_w=({**SM.SOURCE_W, "aac_mt": a.w_mt} if a.w_mt else None), lang_w=({k: float(v) for k, v in (x.split(":") for x in a.lang_w.split(","))} if a.lang_w else None), en_aac_w=a.en_aac_w, identity_p=a.identity_p, near_p=a.near_p, lang_source_w=({"en": {k: float(v) for k, v in (x.split(":") for x in a.en_src_w.split(","))}} if a.en_src_w else None)); dev_set, gen_set = dev_rows(); feeder = Feeder(sampler, step)
log(f"dev loss rows {len(dev_set)}, greedy rows {len(gen_set)}, token budget {budget[0]}, minutes {a.minutes}")
m.train(); t0 = time.time() - t_used; last_save = last_export = time.time(); tstart = time.time(); s_start = step
win = {"loss": 0.0, "n": 0, "real": 0, "pad": 0}; ooms = 0; wait = 0.0
def lr_at(s, t):
    warm = min(1.0, (s - warm0 + 1) / a.warmup) if a.warmup else 1.0; frac = min(t / (a.minutes * 60), 1.0)
    return (a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * frac))) * warm
while True:
    tw = time.time(); ids, att, lab = feeder.get(); wait += time.time() - tw
    for g in opt.param_groups: g["lr"] = lr_at(step, t_used)
    try:
        ids, att, lab = ids.to(DEV, non_blocking=True), att.to(DEV, non_blocking=True), lab.to(DEV, non_blocking=True)
        loss, ntgt = batch_loss(ids, att, lab); opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    except torch.cuda.OutOfMemoryError:
        ooms += 1; opt.zero_grad(set_to_none=True); del ids, att, lab; torch.cuda.empty_cache(); budget[0] = int(budget[0] * 0.88)
        log(f"CUDA OOM #{ooms}: batch skipped, token budget -> {budget[0]}")
        if budget[0] < 700: log("token budget too small, giving up"); save(); sys.exit(3)
        continue
    step += 1; t_used = time.time() - t0; win["loss"] += loss.item(); win["n"] += 1; win["real"] += int(att.sum()); win["pad"] += ids.numel()
    if step % 50 == 0:
        el = time.time() - tstart
        log(f"step {step} loss {win['loss']/win['n']:.4f} lr {opt.param_groups[0]['lr']:.2e} tok/s {win['real']/max(el, 1e-9):.0f} real/padded {win['real']/win['pad']:.3f} budget {budget[0]} "
            f"feeder_wait {100*wait/max(el,1e-9):.1f}% gnorm {float(gn):.2f} mem {torch.cuda.max_memory_allocated()/2**30 if DEV.type=='cuda' else 0:.1f}G elapsed {t_used/60:.1f}m")
        win = {"loss": 0.0, "n": 0, "real": 0, "pad": 0}; tstart = time.time(); wait = 0.0
    if a.eval_every and step % a.eval_every == 0:
        dl, per = dev_loss(dev_set); best_dev = min(best_dev, dl); log(f"  dev loss {dl:.4f} " + " ".join(f"{k}={v:.3f}" for k, v in per.items()) + f" (best {best_dev:.4f})")
    if a.gen_every and step % a.gen_every == 0:
        em, viol = gen_em(gen_set); log(f"  greedy exact-match % {em}  multiset-violations % {viol}")
        if em["all"] > best_em: best_em = em["all"]; export("best_em.pt"); log(f"  new best exact match {best_em} -> best_em.pt")
    if time.time() - last_save > a.save_minutes * 60: save(); last_save = time.time()
    if time.time() - last_export > a.export_minutes * 60: export(f"adapter_step{step}.pt"); last_export = time.time()
    if STOP_SIGNAL[0] or t_used / 60 >= a.minutes or (a.max_steps and step - s_start >= a.max_steps): break
stop.set()
dl, per = dev_loss(dev_set); log(f"final dev loss {dl:.4f} " + " ".join(f"{k}={v:.3f}" for k, v in per.items()))
em, viol = gen_em(gen_set); log(f"final greedy exact-match % {em}  multiset-violations % {viol}")
if em["all"] > best_em: best_em = em["all"]; export("best_em.pt")
export("adapter_final.pt"); save(); log("saved", ck, "| finished" if not STOP_SIGNAL[0] else "| stopped by signal")
sys.exit(0)
