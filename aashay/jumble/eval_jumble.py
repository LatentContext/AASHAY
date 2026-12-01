"""Phase J.7 evaluation of jumble solvers on the frozen test jumbles (same input for every system).
Systems: identity (as presented), random (seeded), count-beam (suffix-index LM, Phase J.5 'Model B').  Neural n-best solver: eval_neural.py.
Metrics: exact match (canonical), normalised unit edit distance, multiset violations (0 by construction here), by lang/mode/tier; 10,000-rep paired bootstrap vs identity.
  python3 eval_jumble.py --langs en hi mr gu --max-items 0 --beam 8 --cap 5"""
import argparse, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); from aashay_lm import suffix, jumble
COR = os.path.join(HERE, "..", "data", "corpora")
ap = argparse.ArgumentParser(); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--max-items", type=int, default=0)
ap.add_argument("--beam", type=int, default=8); ap.add_argument("--cap", type=int, default=5); ap.add_argument("--general", type=int, default=100000)
ap.add_argument("--split", choices=["dev", "test"], default="test"); ap.add_argument("--est", choices=["raw", "interp"], default="raw", help="raw = longest-match estimator (run 1); interp = absolute-discount interpolation of all context lengths")
ap.add_argument("--D", type=float, default=0.95); ap.add_argument("--merge", action="store_true", help="beam search with hypothesis recombination (same answer for a wide beam, more accuracy per unit of time)"); ap.add_argument("--extra", default="", help="extra corpora files (names without .txt, comma separated) added to the index, e.g. aac_mt"); ap.add_argument("--tag", default="", help="appended to the output file names so earlier results are not overwritten"); a = ap.parse_args()
def lines(lang, name, cap=None):
    p = f"{COR}/{lang}/{name}.txt"
    L = [l.split() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
    return L[:cap] if cap else L
def unit_logp(ix, cap, lam=0.15, add_k=0.5):
    if a.est == "interp": return jumble.unit_logp_interp(ix, cap, a.D)             # the library's memoised version (identical values)
    V = len(ix.vocab) + 1; tot = sum(ix.uni.values())
    def w_lp(hist, w):
        if a.est == "interp": return math.log(ix.interp_probs([suffix.BOS] + hist, [w], cap, "abs", a.D)[0][0])
        p, _ = ix.prob_raw([suffix.BOS] + hist, w, cap); p = (1 - lam) * p + lam * ((ix.uni.get(ix.vocab.get(w, -1), 0) + add_k) / (tot + add_k * V)); return math.log(p)
    def f(prefix, unit):
        hist = [w for u in prefix for w in u.split()]
        if unit is None: return w_lp(hist, suffix.EOS)
        s = 0.0
        for w in unit.split(): s += w_lp(hist, w); hist.append(w)
        return s
    return f
res = {}
for lang in a.langs:
    t0 = time.time(); sents = lines(lang, "aac_train") + lines(lang, "conversational") + lines(lang, "general", a.general) + [x for n in filter(None, a.extra.split(",")) for x in lines(lang, n)]
    ix = suffix.SuffixIndex(sents, max_ctx=a.cap); lp = unit_logp(ix, a.cap); print(lang, "index", len(sents), "sentences", f"{time.time()-t0:.0f}s", flush=True)
    items = [json.loads(l) for l in open(f"{HERE}/data/{lang}_{a.split}.jsonl", encoding="utf-8")]
    if a.max_items: random.Random(3).shuffle(items); items = items[:a.max_items]
    rng = random.Random(5); rows = []
    for it in items:
        gold = tuple(it["gold"]); jm = tuple(it["jumbled"]); rnd = list(jm); rng.shuffle(rnd)
        t1 = time.perf_counter(); cb = jumble.beam(lp, list(jm), a.beam, ctx=(a.cap if a.merge else None)); ms = (time.perf_counter() - t1) * 1000
        rows.append({"id": it["id"], "mode": it["mode"], "tier": it["tier"], "n": it["n_units"], "ms": ms,
                     "identity": jumble.metrics(jm, gold), "random": jumble.metrics(rnd, gold), "count_beam": jumble.metrics(cb, gold)})
    def agg(rs, sysn): return {"exact": round(100 * sum(r[sysn]["exact"] for r in rs) / len(rs), 2), "ned": round(sum(r[sysn]["ned"] for r in rs) / len(rs), 4),
                                 "violations": sum(r[sysn]["multiset_violation"] for r in rs)}
    out = {"items": len(rows), "mean_ms_count_beam": round(sum(r["ms"] for r in rows) / len(rows), 2)}
    for sysn in ("identity", "random", "count_beam"):
        out[sysn] = agg(rows, sysn)
        out[sysn]["by_mode"] = {m: agg([r for r in rows if r["mode"] == m], sysn)["exact"] for m in ("word", "chunk")}
        out[sysn]["by_tier"] = {t: agg([r for r in rows if r["tier"] == t], sysn)["exact"] for t in ("tiny", "basic", "intermediate", "hard") if any(r["tier"] == t for r in rows)}
    rng2 = random.Random(0); n = len(rows); d = []
    for _ in range(10000):
        idx = [rng2.randrange(n) for _ in range(n)]; d.append(100 * sum(rows[i]["count_beam"]["exact"] - rows[i]["identity"]["exact"] for i in idx) / n)
    d.sort(); out["count_beam_minus_identity_exact_ci95"] = [round(d[250], 2), round(d[9749], 2)]
    res[lang] = out; print(lang, json.dumps(out, ensure_ascii=False), flush=True)
    json.dump(rows, open(f"{HERE}/data/per_item_count_beam_{lang}.json" if (a.est, a.split) == ("raw", "test") else f"{HERE}/data/per_item_count_{a.est}_{a.split}_{lang}{a.tag}.json", "w"))
json.dump({"beam": a.beam, "cap": a.cap, "languages": res}, open(f"{HERE}/../results/jumble_count_baseline_{'_'.join(a.langs)}.json" if (a.est, a.split) == ("raw", "test") else f"{HERE}/../results/jumble_count_{a.est}_{a.split}_{'_'.join(a.langs)}{a.tag}.json", "w"), indent=1)
