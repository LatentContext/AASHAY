"""Phase J.3 Model A: LoRA fine-tune of BLOOM-560m (fp16 base) to restore the original order of a jumbled sentence.  All four languages in one adapter.
Prompt:  '<lang>\\nJumbled: a / b / c\\nCorrect:'   target: ' <sentence><eos>' (loss on the target only).  Resumable, time-budgeted.
  python train_jumble.py --out ckpt/jumble_v1 --minutes 240 [--max-steps N] [--resume]"""
import argparse, json, math, os, random, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora, lora_state, lora_params
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "jumble", "data")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--per-lang", type=int, default=250000)
ap.add_argument("--resume", action="store_true"); ap.add_argument("--fp32", action="store_true"); ap.add_argument("--model", default="bigscience/bloom-560m"); ap.add_argument("--total-steps", type=int, default=60000); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); random.seed(0); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(a.model); EOS = tok.eos_token_id
def prompt(r): return f"{r['lang']}\nJumbled: {' / '.join(r['jumbled'])}\nCorrect:"
def load(split, cap):
    rows = []
    for lang in ("en", "hi", "mr", "gu"):
        rs = [json.loads(l) for l in open(f"{DATA}/{lang}_{split}.jsonl", encoding="utf-8")]
        random.Random(1).shuffle(rs); rs = rs[:cap]
        while split == "train" and len(rs) < cap // 2 and rs: rs = rs + rs      # upsample small languages up to half the cap
        rows += rs
    random.Random(2).shuffle(rows); return rows
train = load("train", a.per_lang); dev = load("dev", 400)
def enc(r):
    p = tok(prompt(r))["input_ids"]; t = tok(" " + r["text"])["input_ids"] + [EOS]
    return p + t, [-100] * len(p) + t
m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=(torch.float32 if a.fp32 else torch.float16)).cuda(); m.requires_grad_(False); m.gradient_checkpointing_enable() if False else None
n = add_lora(m, a.rank, 2 * a.rank); params = lora_params(m); print(f"lora modules {n}, trainable {sum(p.numel() for p in params)/1e6:.1f}M, train {len(train)}, dev {len(dev)}", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); scaler = torch.amp.GradScaler("cuda", enabled=not a.fp32)
step, t_used = 0, 0.0; ck = os.path.join(a.out, "last.pt")
if a.resume and os.path.exists(ck):
    s = torch.load(ck, map_location="cuda"); m.load_state_dict(s["lora"], strict=False); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"]); step, t_used = s["step"], s["t_used"]; print("resumed at step", step, flush=True)
def save():
    torch.save({"lora": lora_state(m), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "t_used": t_used, "rank": a.rank, "model": a.model}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
def batch(rows):
    e = [enc(r) for r in rows]; L = max(len(x[0]) for x in e)
    ids = torch.tensor([x[0] + [EOS] * (L - len(x[0])) for x in e]).cuda(); lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in e]).cuda()
    att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in e]).cuda(); return ids, att, lab
def target_logits(ids, att, lab):
    """hidden states -> lm_head only at target positions (BLOOM's 250k vocab makes full-sequence logits huge)"""
    h = m.transformer(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]; y = lab[:, 1:]; mk = y != -100
    return m.lm_head(h[mk]).float(), y[mk]
def dev_loss():
    m.eval(); tot = cnt = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
        for i in range(0, len(dev), 32):
            ids, att, lab = batch(dev[i:i + 32]); lg, y = target_logits(ids, att, lab)
            l = torch.nn.functional.cross_entropy(lg, y, reduction="sum"); tot += l.item(); cnt += y.numel()
    m.train(); return tot / cnt
m.train(); t0 = time.time() - t_used; last_save = time.time(); toks = 0; tl = 0.0; tn = 0; ep_pos = (step * a.bs) % len(train); tstart = time.time(); s0 = step
while True:
    rows = [train[(ep_pos + i) % len(train)] for i in range(a.bs)]; ep_pos = (ep_pos + a.bs) % len(train)
    lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(step / a.total_steps, 1)))
    for g in opt.param_groups: g["lr"] = lr
    ids, att, lab = batch(rows)
    with torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
        lg, y = target_logits(ids, att, lab)
    loss = torch.nn.functional.cross_entropy(lg, y)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
    step += 1; toks += int(att.sum()); tl += loss.item(); tn += 1; t_used = time.time() - t0
    if step % 100 == 0:
        print(f"step {step} loss {tl/tn:.4f} lr {lr:.2e} tok/s {toks/(time.time()-tstart):.0f} elapsed {t_used/60:.1f}m", flush=True); tl = tn = 0
    if step % 1000 == 0:
        print(f"  dev loss {dev_loss():.4f}", flush=True)
    if time.time() - last_save > 600: save(); last_save = time.time()
    if t_used / 60 >= a.minutes or (a.max_steps and step - s0 >= a.max_steps): break
print(f"final dev loss {dev_loss():.4f}", flush=True); save(); print("saved", ck, flush=True)
