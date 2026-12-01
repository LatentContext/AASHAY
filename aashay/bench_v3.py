"""Phase C: predictor v3 (in-domain model + enlarged-text model + big-vocabulary pool) vs the honest production baseline (predictor_v2 trained on
aac_train only, results/per_item_v2_<split>_<lang>.json), same KSR@5 harness, same frozen messages, paired bootstrap.  Tune on DEV; TEST once.
   python3 bench_v3.py --split dev --tag _a --cfgs "rep=12;w_inf=0.7" "rep=1;w_inf=0.7" ...    (each config is  key=value;key=value)"""
import argparse, json, multiprocessing as mp, os, random, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from aashay_lm import ksr, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--workers", type=int, default=13); ap.add_argument("--shards", type=int, default=7)
ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--general", type=int, default=200000, help="cap on general-text lines per language (conversational is always used in full)")
ap.add_argument("--aac-extra", default="", help="extra in-domain training files (relative to data/corpora/<lang>/), comma separated, e.g. aac_mt.txt"); ap.add_argument("--big-extra", default="", help="extra files added to the enlarged-text model ONLY (not to the in-domain model), e.g. aac_mt.txt"); ap.add_argument("--tag", default="")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cfgs", nargs="+", default=["rep=12;w_inf=0.7"]); a = ap.parse_args()
LANGS = a.langs.split(","); COR = f"{HERE}/data/corpora"
def rd(lang, name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def parse(c):
    d = {}
    for kv in c.split(";"):
        if kv.strip(): k, v = kv.split("="); d[k.strip()] = (float(v) if re.fullmatch(r"-?\d+\.\d*", v) else int(v) if re.fullmatch(r"-?\d+", v) else v)
    return d
M, EVAL = {}, {}; t0 = time.time()
for lang in LANGS:
    ev = rd(lang, a.split)[:a.limit or None]; EVAL[lang] = ev
    block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(lang, n)}                     # no dev/test sentence may be trained on
    aac = rd(lang, "aac_train") + [l for f in filter(None, a.aac_extra.split(",")) for l in rd(lang, f[:-4] if f.endswith(".txt") else f)]
    gen = rd(lang, "general"); random.Random(5).shuffle(gen); big = rd(lang, "conversational") + gen[:a.general] + aac + [l for f in filter(None, a.big_extra.split(",")) for l in rd(lang, f[:-4] if f.endswith(".txt") else f)]
    aac = [x for x in aac if " ".join(P2.words_of(x, lang)) not in block]; big = [x for x in big if " ".join(P2.words_of(x, lang)) not in block]
    M[lang] = v3.V3(lang, aac, big); print(f"{lang}: aac {M[lang].n_aac} big {M[lang].n_big} sentences, vocab {len(M[lang].words)}  built {time.time()-t0:.0f}s", flush=True)
CF = [parse(c) for c in a.cfgs]
def task(t):
    lang, ci, sh = t; t1 = time.time(); pr = M[lang].predictor(CF[ci]); items = EVAL[lang][sh::a.shards]
    return t, [ksr.replay(x, pr) for x in items], time.time() - t1
if __name__ == "__main__":
    tasks = [(l, ci, s) for l in LANGS for ci in range(len(CF)) for s in range(a.shards)]; out = {}; t1 = time.time(); done = 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for (lang, ci, sh), res, sec in pool.imap_unordered(task, tasks):
            out.setdefault((lang, ci), {})[sh] = res; done += 1
            if done % 14 == 0 or done == len(tasks): print(f"[{done}/{len(tasks)}] elapsed {time.time()-t1:.0f}s", flush=True)
    def boot(x, y, reps=2000, seed=7):
        rnd = random.Random(seed); n = len(x); d = []
        for _ in range(reps):
            ix = [rnd.randrange(n) for _ in range(n)]; lx = sum(x[i][0] for i in ix); ly = sum(y[i][0] for i in ix)
            d.append(100 * (lx - sum(x[i][1] for i in ix)) / lx - 100 * (ly - sum(y[i][1] for i in ix)) / ly)
        d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
    final = {"split": a.split, "baseline": "predictor_v2 trained on aac_train only", "general_cap": a.general, "aac_extra": a.aac_extra, "big_extra": a.big_extra, "seconds": round(time.time() - t0), "languages": {}}
    for (lang, ci), sh in sorted(out.items()):
        items = [r for s in sorted(sh) for r in sh[s]]; lit = sum(i[0] for i in items); pr = sum(i[1] for i in items); e = {"cfg": a.cfgs[ci], "ksr5": round(100 * (lit - pr) / lit, 2), "items": len(items)}
        bp = f"{HERE}/results/per_item_v2_{a.split}_{lang}.json"
        if os.path.exists(bp) and not a.limit:
            base = json.load(open(bp)); bl = sum(i[0] for i in base); bk = sum(i[1] for i in base); e["v2_ksr5"] = round(100 * (bl - bk) / bl, 2); e["minus_v2_ci95"] = boot(items, base)
        final["languages"].setdefault(lang, []).append(e); json.dump(items, open(f"{HERE}/results/per_item_v3{a.tag}_{a.split}_{lang}_{ci}.json", "w"))
    json.dump(final, open(f"{HERE}/results/v3{a.tag}_{a.split}.json", "w"), indent=1)
    for lang, es in final["languages"].items():
        print(lang); [print(f"   {e['ksr5']:6.2f}  (v2 {e.get('v2_ksr5','')})  {e.get('minus_v2_ci95','')}  {e['cfg']}") for e in es]
