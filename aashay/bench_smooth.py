"""Phase C (next-word, CPU): does interpolating ALL suffix lengths (Witten-Bell / absolute discounting) fix the finding that a longer
context did not help?  Same enlarged training text as bench_words.py.  Tune on DEV; run the frozen TEST once with the chosen configs.
   python3 bench_smooth.py --split dev  [--workers 14] [--limit N]
   python3 bench_smooth.py --split test --configs wb:2,wb:15      (only after dev picked them)
A config is  <method>:<cap>  with method in longest | wb | abs0.6 | abs0.75 | abs0.9  and cap an int (15 = 'unbounded', index max_ctx 15).
'longest' = the previous estimator (longest supported suffix only); it is the control."""
import argparse, json, math, multiprocessing as mp, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from aashay_lm import suffix, ksr
COR = os.path.join(HERE, "data", "corpora")
ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--workers", type=int, default=14)
ap.add_argument("--general", type=int, default=150000); ap.add_argument("--shards", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--aac-rep", type=int, default=1, help="repeat the in-domain aac_train sentences this many times in the index")
ap.add_argument("--tag", default=""); ap.add_argument("--control", default="longest:2")
ap.add_argument("--configs", default="longest:2,longest:15,wb:2,wb:5,wb:15,abs0.75:2,abs0.75:5,abs0.75:15,abs0.9:15,abs0.6:15"); a = ap.parse_args()
CONFIGS = a.configs.split(","); LANGS = a.langs.split(",")
def lines(lang, name, cap=None):
    p = f"{COR}/{lang}/{name}.txt"; L = [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
    return L[:cap] if cap else L
IX, PRED, EVAL = {}, {}, {}
def predictor(lang, cfg):
    k = (lang, cfg)
    if k not in PRED:
        m, cap = cfg.split(":"); cap = int(cap)
        PRED[k] = suffix.make_predictor(IX[lang], cap=cap) if m == "longest" else suffix.make_predictor_interp(IX[lang], cap=cap, method="wb" if m == "wb" else "abs", D=0.75 if m == "wb" else float(m[3:]))
    return PRED[k]
for lang in LANGS:
    t0 = time.time(); tr = lines(lang, "aac_train") * a.aac_rep + lines(lang, "conversational") + lines(lang, "general", a.general)
    IX[lang] = suffix.SuffixIndex([s.split() for s in tr], max_ctx=15)
    EVAL[lang] = lines(lang, a.split)[:a.limit or None]; print(lang, "index", len(tr), "train sentences", f"{time.time()-t0:.0f}s", a.split, len(EVAL[lang]), flush=True)
def task(t):
    lang, cfg, sh = t; items = EVAL[lang][sh::a.shards]; t0 = time.time(); m, cap = cfg.split(":"); cap = int(cap)
    res = [ksr.replay(x, predictor(lang, cfg)) for x in items]
    if m == "longest": pp = suffix.perplexity(IX[lang], [x.split() for x in items], cap=cap, lam=0.2)
    else: pp = suffix.perplexity_interp(IX[lang], [x.split() for x in items], cap=cap, method="wb" if m == "wb" else "abs", D=0.75 if m == "wb" else float(m[3:]))
    return t, res, pp, time.time() - t0
if __name__ == "__main__":
    tasks = [(l, c, s) for l in LANGS for c in CONFIGS for s in range(a.shards)]; out = {}; t0 = time.time(); done = 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for (lang, cfg, sh), res, pp, sec in pool.imap_unordered(task, tasks):
            o = out.setdefault((lang, cfg), {"shards": {}, "sym": 0, "logsum": 0.0, "ord": 0.0}); o["shards"][sh] = res
            o["sym"] += pp["symbols"]; o["logsum"] += math.log(pp["ppl"]) * pp["symbols"]; o["ord"] += pp["mean_effective_order"] * pp["symbols"]
            done += 1; print(f"[{done}/{len(tasks)}] {lang} {cfg} shard {sh} {sec:.0f}s elapsed {time.time()-t0:.0f}s", flush=True)
    for o in out.values(): o["items"] = [r for sh in sorted(o["shards"]) for r in o["shards"][sh]]      # shard order => same item order for every config
    def boot(x, y, reps=2000, seed=7):
        """paired bootstrap 95% interval of KSR(x) - KSR(y) over the same messages"""
        import random; rnd = random.Random(seed); n = len(x); d = []
        for _ in range(reps):
            ix = [rnd.randrange(n) for _ in range(n)]
            lx = sum(x[i][0] for i in ix); ly = sum(y[i][0] for i in ix)
            d.append(100 * (lx - sum(x[i][1] for i in ix)) / lx - 100 * (ly - sum(y[i][1] for i in ix)) / ly)
        d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
    final = {"split": a.split, "data": "aac_train+conversational+general<=%d" % a.general, "unbounded": "suffix length <= 15", "aac_rep": a.aac_rep, "control": a.control, "seconds": round(time.time() - t0), "languages": {}}
    for (lang, cfg), o in sorted(out.items()):
        lit = sum(i[0] for i in o["items"]); pr = sum(i[1] for i in o["items"])
        final["languages"].setdefault(lang, {})[cfg] = {"ksr5": round(100 * (lit - pr) / lit, 2), "items": len(o["items"]), "ppl": round(math.exp(o["logsum"] / o["sym"]), 2), "mean_effective_order": round(o["ord"] / o["sym"], 2)}
        ctl = out.get((lang, a.control))
        if ctl and cfg != a.control: final["languages"][lang][cfg]["ksr_minus_control_ci95"] = boot(o["items"], ctl["items"])
        json.dump(o["items"], open(f"{HERE}/results/per_item_smooth{a.tag}_{a.split}_{lang}_{cfg.replace(':', '_')}.json", "w"))
    json.dump(final, open(f"{HERE}/results/smooth{a.tag}_{a.split}.json", "w"), indent=1)
    for l, r in final["languages"].items():
        print(l); [print("  ", c, "KSR", v["ksr5"], "ppl", v["ppl"], "order", v["mean_effective_order"], v.get("ksr_minus_control_ci95", "")) for c, v in r.items()]
