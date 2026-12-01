"""Fluency scores for the neural solver's n-best (GPU, a few minutes): log P(sentence) under BLOOM-560m + the retrained per-language LM adapter (lm_rerank format:
[BOS] + tokens, sum of log-probs of all tokens after BOS).  This is an independent judge of "does this read like a sentence", used by combine_nbest.py (--lm-tag).
Reads results/per_item_jumble_neural<tag>_<split>_<lang>_beam<B>.json (written by eval_neural2.py), writes results/per_item_jumble_lmscore<outtag>_<split>_<lang>.json = {id: [logp per n-best candidate]}.
   python3 rescore_with_lm.py --tag _v2 --beam 8 --adapters ../train/ckpt/lm_adapters_v3 --out-tag _lmv3 --splits dev test"""
import argparse, json, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora
import predictor_v2 as P2
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_v2"); ap.add_argument("--beam", type=int, default=8); ap.add_argument("--adapters", required=True); ap.add_argument("--out-tag", default="_lm"); ap.add_argument("--pool", action="store_true", help="score the joint pool (score_pool.py) instead of the neural n-best")
ap.add_argument("--splits", nargs="+", default=["dev", "test"]); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--device", default="cuda"); ap.add_argument("--budget", type=int, default=2400); a = ap.parse_args()
RES = os.path.join(HERE, "..", "results"); DEV = torch.device(a.device); tok = AutoTokenizer.from_pretrained("bigscience/bloom-560m"); BOS = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else BOS
m = AutoModelForCausalLM.from_pretrained("bigscience/bloom-560m", torch_dtype=torch.float32).to(DEV).eval(); m.requires_grad_(False); ad = {}
for l in a.langs:
    p = os.path.join(a.adapters, l + ".pt")
    if os.path.exists(p): s = torch.load(p, map_location="cpu"); s = s["lora"] if "lora" in s else s; ad[l] = {k: v.float().to(DEV) for k, v in s.items()}
r = next(v.shape[1] for k, v in next(iter(ad.values())).items() if k.endswith(".A")); add_lora(m, r, 2 * r); print("adapters", sorted(ad), "rank", r, flush=True)
@torch.no_grad()
def seq_logp(texts):
    ids = [[BOS] + e for e in tok(texts, add_special_tokens=False)["input_ids"]]; order = sorted(range(len(ids)), key=lambda i: len(ids[i])); out = [0.0] * len(ids); i = 0
    while i < len(order):
        j = i
        while j < len(order) and (j - i + 1) * len(ids[order[j]]) <= a.budget: j += 1
        j = max(j, i + 1); idx = order[i:j]; L = max(len(ids[k]) for k in idx)
        x = torch.full((len(idx), L), PAD, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for b, k in enumerate(idx): x[b, :len(ids[k])] = torch.tensor(ids[k]); att[b, :len(ids[k])] = 1
        x, att = x.to(DEV), att.to(DEV); h = m.transformer(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]; tgt = x[:, 1:]; mk = att[:, 1:].float()
        for c in range(0, len(idx), 8):                                # 8 sequences at a time: [8 x L x 250k] logits
            lp = torch.log_softmax(m.lm_head(h[c:c + 8]).float(), -1).gather(2, tgt[c:c + 8, :, None])[..., 0] * mk[c:c + 8]
            for b, v in enumerate(lp.sum(1).tolist()): out[idx[c + b]] = v
        i = j
    return out
for split in a.splits:
    for lang in a.langs:
        p = f"{RES}/per_item_jumble_pool{a.tag}_{split}_{lang}.json" if a.pool else f"{RES}/per_item_jumble_neural{a.tag}_{split}_{lang}_beam{a.beam}.json"
        if not os.path.exists(p) or lang not in ad: print("skip", split, lang); continue
        rows = json.load(open(p, encoding="utf-8")); m.load_state_dict(ad[lang], strict=False); t0 = time.time()
        texts = [" ".join(P2.words_of(c, lang)) for r_ in rows for c, _ in r_["nbest"]]; lp = seq_logp(texts); k = 0; res = {}
        for r_ in rows: n = len(r_["nbest"]); res[r_["id"]] = [round(v, 4) for v in lp[k:k + n]]; k += n
        json.dump(res, open(f"{RES}/per_item_jumble_lmscore{a.out_tag}_{split}_{lang}.json", "w"))
        print(split, lang, len(rows), "items,", len(texts), "candidates scored in", round(time.time() - t0), "s", flush=True)
