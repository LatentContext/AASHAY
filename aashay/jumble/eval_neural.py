"""Neural jumble solver eval (Model A, LoRA BLOOM-560m): n-best beam generation, then the multiset filter ('reject and repair'):
the first n-best candidate whose units use exactly the input multiset wins; if none does, fall back to the count-beam solver (Model B).
  python eval_neural.py --ckpt ../train/ckpt/jumble_v1/last.pt --langs en hi mr gu --max-items 300 --beams 4 8 16"""
import argparse, json, os, random, sys, time, torch
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train")); sys.path.insert(0, os.path.join(HERE, ".."))
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora
from aashay_lm import jumble
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--max-items", type=int, default=300)
ap.add_argument("--beams", nargs="+", type=int, default=[8]); ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "jumble_neural.json")); a = ap.parse_args()
s = torch.load(a.ckpt, map_location="cpu"); tok = AutoTokenizer.from_pretrained(s["model"])
m = AutoModelForCausalLM.from_pretrained(s["model"], torch_dtype=torch.float32).cuda().eval(); add_lora(m, s["rank"], 2 * s["rank"]); m.load_state_dict({k: v.cuda() for k, v in s["lora"].items()}, strict=False)
def prompt(r): return f"{r['lang']}\nJumbled: {' / '.join(r['jumbled'])}\nCorrect:"
def solve(it, beam):
    ids = tok(prompt(it), return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        out = m.generate(ids, num_beams=beam, num_return_sequences=beam, max_new_tokens=int(it["n_words"] * 4 + 12), do_sample=False, early_stopping=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    cands = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in out]
    want = Counter(" ".join(it["jumbled"]).split())
    for c in cands:
        if Counter(c.split()) == want: return c, True
    return cands[0], False
res = {"ckpt": a.ckpt, "step": s["step"], "languages": {}}
for lang in a.langs:
    items = [json.loads(l) for l in open(f"{HERE}/data/{lang}_test.jsonl", encoding="utf-8")]
    random.Random(3).shuffle(items); items = items[:a.max_items]; res["languages"][lang] = {}
    for beam in a.beams:
        t0 = time.time(); ex = viol_raw = 0; per = []
        for it in items:
            pred, ok = solve(it, beam); good = pred == it["text"]; ex += good; viol_raw += (not ok); per.append({"id": it["id"], "mode": it["mode"], "tier": it["tier"], "exact": good, "valid": ok})
        r = {"items": len(items), "exact": round(100 * ex / len(items), 2), "no_valid_candidate_rate": round(100 * viol_raw / len(items), 2), "s_per_item": round((time.time() - t0) / len(items), 2),
             "by_mode": {md: round(100 * sum(p["exact"] for p in per if p["mode"] == md) / max(1, sum(p["mode"] == md for p in per)), 2) for md in ("word", "chunk")},
             "by_tier": {t: round(100 * sum(p["exact"] for p in per if p["tier"] == t) / sum(p["tier"] == t for p in per), 2) for t in ("tiny", "basic", "intermediate", "hard") if any(p["tier"] == t for p in per)}}
        res["languages"][lang][f"beam{beam}"] = r; print(lang, beam, json.dumps(r), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
