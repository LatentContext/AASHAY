"""Joint candidate pool (GPU, about a quarter of an hour for dev + test): the neural solver's saved n-best PLUS the n-gram search's final beam (count_nbest.py), every candidate with the neural
model's own log-probability (forced decoding; identical to the beam's score for the sequences the beam found, checked to 3e-4).  combine_nbest.py --pool then chooses among all of them with the
neural score, the n-gram score and optionally the LM score.  Output rows keep the layout of eval_neural2.py's per-item files (key "nbest"), so rescore_with_lm.py --pool and combine_nbest.py
--pool read them unchanged:  results/per_item_jumble_pool<tag>_<split>_<lang>.json = [{"id", "nbest": [[sentence, neural_logprob], ...], "from": ["neural"|"count"|"both", ...]}].
   python3 score_pool.py --adapter ../train/ckpt/jumble_v2/adapter_final.pt --tag _v2 --beam 8 --splits dev test"""
import argparse, json, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import neural
ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--tag", default="_v2"); ap.add_argument("--beam", type=int, default=8); ap.add_argument("--splits", nargs="+", default=["dev", "test"])
ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="fp32"); ap.add_argument("--max-items", type=int, default=0); a = ap.parse_args()
RES = os.path.join(HERE, "..", "results"); S = neural.Solver(a.adapter, device=a.device, dtype=a.dtype); print("solver", S.info, flush=True)
for split in a.splits:
    for lang in a.langs:
        pn, pc = f"{RES}/per_item_jumble_neural{a.tag}_{split}_{lang}_beam{a.beam}.json", f"{RES}/per_item_count_nbest_{split}_{lang}.json"
        if not (os.path.exists(pn) and os.path.exists(pc)): print("skip", split, lang, "(missing input)"); continue
        items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{HERE}/data/{lang}_{split}.jsonl", encoding="utf-8")}; cnt = json.load(open(pc, encoding="utf-8")); rows = []; t0 = time.time(); scored = 0
        src = json.load(open(pn, encoding="utf-8")); src = src[:a.max_items] if a.max_items else src
        for k, r in enumerate(src):
            it = items[r["id"]]; units = it["jumbled"]; pool = {}; frm = {}
            for t, lp in r["nbest"]: pool[t] = lp; frm[t] = "neural"
            need = []
            for t, _ in cnt[r["id"]]:
                if t in pool: frm[t] = "both"; continue
                o = neural.decompose(t, units)
                if o is None: continue                                                   # cannot happen for an n-gram candidate; skip rather than guess
                need.append((t, [units[i] for i in o])); frm[t] = "count"
            if need:
                for (t, _), lp in zip(need, S.score_orders(lang, units, [o for _, o in need])): pool[t] = round(lp, 3)
                scored += len(need)
            texts = list(pool); rows.append({"id": r["id"], "nbest": [[t, pool[t]] for t in texts], "from": [frm[t] for t in texts]})
            if k % 300 == 0: print(f"  {split} {lang}: {k}/{len(src)} items, {scored} extra candidates scored, {time.time() - t0:.0f}s", flush=True)
        json.dump(rows, open(f"{RES}/per_item_jumble_pool{a.tag}_{split}_{lang}.json", "w"), ensure_ascii=False)
        print(split, lang, len(rows), "items, extra candidates scored:", scored, f"{time.time() - t0:.0f}s", flush=True)
