"""Which saved checkpoint to ship?  Paired comparison on DEV only (the test set is not touched here).
   python3 -I compare_checkpoints.py --ref _v2 --tags _v2ck9506 _v2ck12783 _v2ckbest _v2ck16049 [--beam 4] [--out ../results/checkpoint_comparison_j2.json]
Rule declared before looking at the numbers: keep the reference (the final checkpoint of the run) unless a candidate has a higher pooled exact match whose paired 95% bootstrap interval
(10,000 resamples of the dev items, all four languages pooled) excludes 0 AND that is not worse than the reference by more than --max-lang-drop points in any single language; among such candidates take the highest.  Per-language numbers are printed for information only."""
import argparse, json, os, random
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); LANGS = ["en", "hi", "mr", "gu"]
ap = argparse.ArgumentParser(); ap.add_argument("--ref", default="_v2"); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--beam", type=int, default=4); ap.add_argument("--max-lang-drop", type=float, default=1.5); ap.add_argument("--out", default=""); a = ap.parse_args()
def load(tag):
    out = {}
    for l in LANGS:
        p = f"{RES}/per_item_jumble_neural{tag}_dev_{l}_beam{a.beam}.json"
        if not os.path.exists(p): return None
        out[l] = {r["id"]: r for r in json.load(open(p, encoding="utf-8"))}
    return out
ref = load(a.ref); assert ref, f"no dev per-item files for {a.ref}"
def stats(d): return {l: round(100 * sum(r["exact"] for r in d[l].values()) / len(d[l]), 2) for l in LANGS}
def boot(x, y, reps=10000, seed=3):
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]; d.append(100 * (sum(x[i] for i in ix) - sum(y[i] for i in ix)) / n)
    d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
res = {"reference": a.ref, "beam": a.beam, "rule": f"keep the reference unless a candidate's pooled paired 95% interval of (candidate - reference) is above 0 and no language is worse by more than {a.max_lang_drop} points", "candidates": {}}
ids = [(l, i) for l in LANGS for i in ref[l]]; sr = stats(ref); pool_ref = [int(ref[l][i]["exact"]) for l, i in ids]
res["candidates"][a.ref] = {"per_language": sr, "pooled": round(100 * sum(pool_ref) / len(pool_ref), 2), "macro": round(sum(sr.values()) / 4, 2)}
for t in a.tags:
    d = load(t)
    if not d: print(t, "missing, skipped"); continue
    if any(set(d[l]) != set(ref[l]) for l in LANGS): print(t, "item ids differ from the reference, skipped"); continue
    s = stats(d); pool = [int(d[l][i]["exact"]) for l, i in ids]
    lang_ci = {l: boot([int(d[l][i]["exact"]) for i in ref[l]], [int(ref[l][i]["exact"]) for i in ref[l]]) for l in LANGS}          # same items, same order for both systems
    res["candidates"][t] = {"per_language": s, "pooled": round(100 * sum(pool) / len(pool), 2), "macro": round(sum(s.values()) / 4, 2), "pooled_minus_reference_ci95": boot(pool, pool_ref),
                            "per_language_minus_reference_ci95": lang_ci,
                            "pairwise_order_acc_pooled": round(sum(d[l][i]["pairwise"] for l, i in ids) / len(ids) * 100, 2), "reference_pairwise_order_acc_pooled": round(sum(ref[l][i]["pairwise"] for l, i in ids) / len(ids) * 100, 2)}
better = [(v["pooled"], t) for t, v in res["candidates"].items() if t != a.ref and v["pooled_minus_reference_ci95"][0] > 0 and all(v["per_language"][l] >= sr[l] - a.max_lang_drop for l in LANGS)]
res["chosen"] = max(better)[1] if better else a.ref
# Second, per-language view (added 2026-11-30 after the pooled rule above had been applied to J3, before any J3 test number was read): one adapter per language is how the app already works, so a language can use a
# different run.  Per language: the best candidate whose paired 95% interval of (candidate - reference) in THAT language is above 0, otherwise the reference.  This is a deviation from the declared single-checkpoint rule
# and is reported as such; the rule-chosen system is still evaluated and reported next to it.
res["per_language_rule"] = "DEVIATION (declared after the pooled rule was applied, before any test number of the candidate was read): per language take the highest candidate whose paired 95% interval of (candidate - reference) in that language is above 0, otherwise the reference"
res["per_language_choice"] = {}
for l in LANGS:
    ok = [(v["per_language"][l], t) for t, v in res["candidates"].items() if t != a.ref and v["per_language_minus_reference_ci95"][l][0] > 0]
    res["per_language_choice"][l] = max(ok)[1] if ok else a.ref
for t, v in res["candidates"].items():
    print(f"{t:14s} pooled {v['pooled']:6.2f}  macro {v['macro']:6.2f}  per-language {v['per_language']}  " + (f"diff vs ref {v['pooled_minus_reference_ci95']}" if "pooled_minus_reference_ci95" in v else "(reference)"))
    if "per_language_minus_reference_ci95" in v: print(" " * 15 + "per-language diff vs ref (paired 95% interval):", v["per_language_minus_reference_ci95"])
print("CHOSEN:", res["chosen"], "| per-language choice (deviation, see per_language_rule):", res["per_language_choice"])
if a.out: json.dump(res, open(a.out, "w"), indent=1)
