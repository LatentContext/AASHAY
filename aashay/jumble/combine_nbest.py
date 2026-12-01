"""Model A + Model B (+ LM): rescore the neural solver's n-best with independent fluency judges.
   score(candidate) = neural_logprob + lam_ng * ngram_logprob(sentence + end) + lam_lm * lm_logprob(sentence)
The n-gram model is the CPU model (interpolated suffix index on the enlarged text); the LM term is the retrained BLOOM adapter (rescore_with_lm.py, optional).
Weights are tuned on DEV (exact match; ties go to the smaller total weight) and applied once to TEST.  Inputs: per-item n-best files of eval_neural2.py (top-4 kept).
Output: results/jumble_combined<tag>_beam<B>.json per language: neural-only vs combined exact match, dev grid, paired bootstrap on test.
   python3 combine_nbest.py --tag _v2 --beam 8 [--lm-tag _lmv3] [--test]"""
import argparse, itertools, json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
from aashay_lm import suffix, jumble, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_v2"); ap.add_argument("--beam", type=int, default=8); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"])
ap.add_argument("--extra", default="", help="extra corpora files (names without .txt, comma separated) added to the n-gram index, e.g. aac_mt"); ap.add_argument("--pool", action="store_true", help="candidates = neural n-best + n-gram beam (score_pool.py), not the neural n-best alone"); ap.add_argument("--suffix", default="", help="appended to the output file name (ablations, so the main result is not overwritten)"); ap.add_argument("--lm-tag", default=""); ap.add_argument("--test", action="store_true"); ap.add_argument("--general", type=int, default=100000)
ap.add_argument("--lams-ng", nargs="+", type=float, default=[0, .1, .2, .3, .5, .75, 1, 1.5, 2]); ap.add_argument("--lams-lm", nargs="+", type=float, default=[0, .1, .25, .5, 1, 2])
ap.add_argument("--dump-items", action="store_true", help="also write the answer the chosen weights give for every item (results/per_item_jumble_combined<tag>_<split>_<lang>.json: id, pred, exact, top3), dev always, test with --test"); ap.add_argument("--dump-only", action="store_true", help="with --dump-items: do not rewrite the summary file"); a = ap.parse_args()
COR = os.path.join(HERE, "..", "data", "corpora"); RES = os.path.join(HERE, "..", "results")
def rd(lang, name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def boot(x, y, reps=10000, seed=7):
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]; d.append(100 * (sum(x[i] for i in ix) - sum(y[i] for i in ix)) / n)
    d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
def load(split, lang):
    p = f"{RES}/per_item_jumble_pool{a.tag}_{split}_{lang}.json" if a.pool else f"{RES}/per_item_jumble_neural{a.tag}_{split}_{lang}_beam{a.beam}.json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
def gold_of(split, lang): return {json.loads(l)["id"]: json.loads(l)["text"] for l in open(f"{HERE}/data/{lang}_{split}.jsonl", encoding="utf-8")}
out = {"tag": a.tag, "lm_tag": a.lm_tag, "beam": a.beam, "pool": a.pool, "extra_index_files": a.extra, "general_cap": a.general, "languages": {}}
for lang in a.langs:
    dev = load("dev", lang)
    if dev is None: print(lang, "no dev n-best file, skipped"); continue
    block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(lang, n)}; gen = rd(lang, "general"); random.Random(5).shuffle(gen)
    sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in rd(lang, "aac_train") + rd(lang, "conversational") + gen[:a.general] + [x for n in filter(None, a.extra.split(",")) for x in rd(lang, n)]) if s and s not in block]
    ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); f = jumble.unit_logp_interp(ix, cap=5, D=0.95); cache = {}
    def ng(text):
        if text not in cache: cache[text] = f((), text) + f((text,), None)
        return cache[text]
    def features(split, rows):
        lmf = None
        if a.lm_tag:
            p = f"{RES}/per_item_jumble_lmscore{a.lm_tag}_{split}_{lang}.json"; lmf = json.load(open(p)) if os.path.exists(p) else None
        gold = gold_of(split, lang); F = []
        for r in rows:
            cs = r["nbest"]; F.append(([c[1] for c in cs], [ng(c[0]) for c in cs], lmf[r["id"]] if lmf else [0.0] * len(cs), [c[0].split() == gold[r["id"]].split() for c in cs]))
        return F, lmf is not None
    def acc(F, lg, ll): return [fe[3][max(range(len(fe[0])), key=lambda k: fe[0][k] + lg * fe[1][k] + ll * fe[2][k])] for fe in F]
    def topk(F, lg, ll, ks=(1, 2, 3)):                          # share of items whose original sentence is among the k best by the combined score (what the app can show as alternatives)
        res = {k: 0 for k in ks}
        for fe in F:
            rank = sorted(range(len(fe[0])), key=lambda i: -(fe[0][i] + lg * fe[1][i] + ll * fe[2][i]))
            for k in ks: res[k] += any(fe[3][i] for i in rank[:k])
        return [round(100 * res[k] / len(F), 2) for k in ks]
    Fd, has_lm = features("dev", dev); grid = list(itertools.product(a.lams_ng, a.lams_lm if has_lm else [0.0]))
    res = {g: sum(acc(Fd, *g)) / len(Fd) * 100 for g in grid}; best = max(grid, key=lambda g: (round(res[g], 4), -(g[0] + g[1])))
    e = {"items_dev": len(dev), "uses_lm": has_lm, "dev_neural_only": round(res[(0, 0.0)], 2), "dev_ngram_only_best": round(max(v for g, v in res.items() if g[1] == 0), 2), "chosen_lam_ng_lm": list(best), "dev_combined": round(res[best], 2),
         "dev_oracle_in_nbest": round(100 * sum(any(fe[3]) for fe in Fd) / len(Fd), 2), "dev_top1_top2_top3": topk(Fd, *best)}
    te = None
    if a.test:
        te = load("test", lang)
        if te is not None:
            Ft, _ = features("test", te); base, comb = acc(Ft, 0, 0.0), acc(Ft, *best)
            e.update({"items_test": len(te), "test_neural_only": round(100 * sum(base) / len(te), 2), "test_combined": round(100 * sum(comb) / len(te), 2), "test_combined_minus_neural_ci95": boot(comb, base),
                      "test_oracle_in_nbest": round(100 * sum(any(fe[3]) for fe in Ft) / len(Ft), 2), "test_top1_top2_top3": topk(Ft, *best)})
    if a.dump_items:
        def dump(split, rows, F):
            items = []
            for r, fe in zip(rows, F):
                sc = [fe[0][k] + best[0] * fe[1][k] + best[1] * fe[2][k] for k in range(len(fe[0]))]; order = sorted(range(len(sc)), key=lambda k: -sc[k])
                items.append({"id": r["id"], "pred": r["nbest"][order[0]][0], "exact": bool(fe[3][order[0]]), "top3": [r["nbest"][k][0] for k in order[:3]], "hit_top3": any(fe[3][k] for k in order[:3])})
            json.dump(items, open(f"{RES}/per_item_jumble_combined{a.tag}{a.lm_tag}{a.suffix}_{split}_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
        dump("dev", dev, Fd)
        if a.test and te is not None: dump("test", te, Ft)
    out["languages"][lang] = e; print(lang, json.dumps(e), flush=True)
if not (a.dump_items and a.dump_only): json.dump(out, open(f"{RES}/jumble_combined{a.tag}{a.lm_tag}{a.suffix}_beam{a.beam}.json", "w"), indent=1)
