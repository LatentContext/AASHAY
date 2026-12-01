"""Phase C (next-word, CPU): caps 0/2/5/11/unbounded on the ENLARGED corpora (aac_train + conversational + capped general), frozen test.
Indexes are built once per language, then a process pool (fork, copy-on-write) scores (language, cap, shard-of-test) tasks across all cores.
'unbounded' = suffix length up to 15 words (index max_ctx=15).   python3 bench_words.py [--workers 10] [--general 150000]"""
import argparse, json, math, multiprocessing as mp, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from aashay_lm import suffix, ksr
COR = os.path.join(HERE, "data", "corpora"); CAPS = [0, 2, 5, 11, None]; nm = lambda c: "inf" if c is None else str(c)
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--general", type=int, default=150000); ap.add_argument("--shards", type=int, default=3); a = ap.parse_args()
def lines(lang, name, cap=None):
    p = f"{COR}/{lang}/{name}.txt"; L = [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
    return L[:cap] if cap else L
IX, PRED, TEST = {}, {}, {}
for lang in ("en", "hi", "mr", "gu"):
    t0 = time.time(); tr = lines(lang, "aac_train") + lines(lang, "conversational") + lines(lang, "general", a.general)
    IX[lang] = suffix.SuffixIndex([s.split() for s in tr], max_ctx=15)
    for c in CAPS: PRED[(lang, c)] = suffix.make_predictor(IX[lang], cap=c)
    TEST[lang] = lines(lang, "test"); print(lang, "index", len(tr), "train sentences", f"{time.time()-t0:.0f}s", "test", len(TEST[lang]), flush=True)
def task(t):
    lang, cap, sh = t; items = TEST[lang][sh::a.shards]; t0 = time.time()
    res = [ksr.replay(x, PRED[(lang, cap)]) for x in items]
    ppl = suffix.perplexity(IX[lang], [x.split() for x in items], cap=cap, lam=0.2); raw = suffix.perplexity(IX[lang], [x.split() for x in items], cap=cap)
    return t, res, ppl, raw, time.time() - t0
if __name__ == "__main__":
    tasks = [(l, c, s) for l in ("en", "hi", "mr", "gu") for c in CAPS for s in range(a.shards)]
    out = {}; t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for (lang, cap, sh), res, ppl, raw, sec in pool.imap_unordered(task, tasks):
            o = out.setdefault((lang, cap), {"items": [], "n": 0, "logsum": 0.0, "raw_zero": 0, "sym": 0, "ord": 0.0})
            o["items"] += res; o["sym"] += ppl["symbols"]; o["logsum"] += math.log(ppl["ppl"]) * ppl["symbols"]; o["raw_zero"] += raw["zero_rate"] * raw["symbols"]; o["ord"] += raw["mean_effective_order"] * raw["symbols"]
    final = {"data": "enlarged corpora (aac_train+conversational+general<=%d), test = frozen AAC test messages" % a.general, "unbounded": "suffix length <= 15", "seconds": round(time.time() - t0), "languages": {}}
    for (lang, cap), o in sorted(out.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        lit = sum(i[0] for i in o["items"]); pr = sum(i[1] for i in o["items"])
        final["languages"].setdefault(lang, {})[nm(cap)] = {"ksr5": round(100 * (lit - pr) / lit, 2), "items": len(o["items"]), "ppl_interp_lam0.2": round(math.exp(o["logsum"] / o["sym"]), 2),
            "raw_zero_rate": round(o["raw_zero"] / o["sym"], 4), "mean_effective_order": round(o["ord"] / o["sym"], 2)}
        json.dump(o["items"], open(f"{HERE}/results/per_item_words_{lang}_{nm(cap)}.json", "w"))
    json.dump(final, open(f"{HERE}/results/words_enlarged.json", "w"), indent=1)
    for l, r in final["languages"].items(): print(l, {k: (v["ksr5"], v["ppl_interp_lam0.2"]) for k, v in r.items()})
