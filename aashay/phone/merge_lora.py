"""Merge a LoRA adapter (lm_rerank / train_jumble2 / train_lm format) into BLOOM-560m and save a plain Hugging Face checkpoint.
Why: any int8 on-device runtime (llama.cpp GGUF, ONNX Runtime, ...) wants ordinary weights, not a base model plus swappable adapters.  First-party code, torch + transformers only.
   W' = W + s * (A @ B)^T     with s = alpha / r = 2 for every adapter in this project (alpha = 2 r)
   python3 merge_lora.py --adapter ckpt/lm_adapters_v3/hi.pt --out merged_hi [--dtype fp16] [--verify]
--verify compares the token log-probabilities of a few sentences between the base model with the adapter attached (the form lm_rerank uses) and the merged model: they must agree
to float rounding (fp32 merge: about 1e-5).  Keep one merged checkpoint per language (the adapters differ per language)."""
import argparse, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora
ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", default="bigscience/bloom-560m")
ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16"); ap.add_argument("--scale", type=float, default=2.0); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
s = torch.load(a.adapter, map_location="cpu"); lo = s["lora"] if isinstance(s, dict) and "lora" in s else s; lo = {k: v.float() for k, v in lo.items()}
r = next(v.shape[1] for k, v in lo.items() if k.endswith(".A")); print(f"adapter rank {r}, {sum(k.endswith('.A') for k in lo)} modules, scale {a.scale}", flush=True)
base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(a.model)
SENT = ["i want to go home", "मुझे पानी चाहिए", "मला घरी जायचं आहे", "મારે ઘરે જવું છે"]
@torch.no_grad()
def logps(m):
    out = []
    for t in SENT:
        ids = torch.tensor([[tok.bos_token_id or tok.eos_token_id] + tok(t, add_special_tokens=False)["input_ids"]]); lg = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
        out.append(lg.gather(1, ids[0, 1:, None])[:, 0])
    return out
ref = None
if a.verify:                                                         # the unmerged form: LoRA modules attached (what lm_rerank runs)
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval(); add_lora(lm, r, 2 * r); lm.load_state_dict(lo, strict=False); ref = logps(lm); del lm
n = 0
for k in [k for k in lo if k.endswith(".A")]:
    path = k[:-2]; A, B = lo[k], lo[path + ".B"]; lin = base.get_submodule(path)
    with torch.no_grad(): lin.weight += (a.scale * (A @ B)).T.to(lin.weight.dtype)
    n += 1
print("merged", n, "modules", flush=True)
if a.verify:
    got = logps(base); worst = max(float((x - y).abs().max()) for x, y in zip(ref, got)); print(f"VERIFY: max |logp(unmerged LoRA) - logp(merged)| over {sum(len(x) for x in ref)} tokens = {worst:.2e}", "PASS" if worst < 1e-3 else "FAIL")
    if worst >= 1e-3: sys.exit(1)
if a.dtype == "fp16": base = base.half()
os.makedirs(a.out, exist_ok=True); base.save_pretrained(a.out, safe_serialization=True); tok.save_pretrained(a.out); print("saved", a.out, a.dtype)
