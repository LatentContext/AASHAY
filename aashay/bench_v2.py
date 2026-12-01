"""Baseline: the CURRENT production CPU predictor (indic-generative-aac/backend/predictor_v2.py, LM re-ranking off) measured with the
SAME KSR@5 harness and the SAME frozen dev/test messages as the new count models.  This is the system the new work has to beat.
   python3 bench_v2.py --split dev [--workers 14]        writes results/v2_<split>.json (+ per-item files aligned by shard order)"""
import argparse, json, multiprocessing as mp, os, sys, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "indic-generative-aac", "backend"))
from aashay_lm import ksr
import predictor_v2 as P2
ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--workers", type=int, default=14)
ap.add_argument("--shards", type=int, default=7); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--shipped", action="store_true", help="use the SHIPPED predictor_data (contains dev+test text: contaminated, for transparency only)"); a = ap.parse_args()
LANGS = a.langs.split(",")
def lines(lang):
    return [l.strip() for l in open(f"{HERE}/data/corpora/{lang}/{a.split}.txt", encoding="utf-8") if l.strip()][:a.limit or None]
EVAL = {l: lines(l) for l in LANGS}
def train_only(lang):
    """predictor_v2's own model class, trained ONLY on the frozen aac_train split (same normalisation as predictor_data)."""
    sents = []
    for x in [l.strip() for l in open(f"{HERE}/data/corpora/{lang}/aac_train.txt", encoding="utf-8") if l.strip()]:
        ws = P2.words_of(x, lang)
        if ws: sents.append(" ".join(ws))
    return P2.LangModel(lang, sents)
if not a.shipped:
    for l in LANGS: P2._models[l] = train_only(l)                # get_model() now returns the train-only build
def predictor(lang):
    def pred(ctx, prefix, k):
        return [d["word"] for d in P2.predict(list(ctx), lang, prefix=prefix, top_k=k, use_lm=False)]
    return pred
def task(t):
    lang, sh = t; t0 = time.time(); pr = predictor(lang); items = EVAL[lang][sh::a.shards]
    return t, [ksr.replay(x, pr) for x in items], time.time() - t0
if __name__ == "__main__":
    for l in LANGS: P2.get_model(l)                              # build once, children inherit by fork
    tasks = [(l, s) for l in LANGS for s in range(a.shards)]; out = {}; t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for (lang, sh), res, sec in pool.imap_unordered(task, tasks):
            out.setdefault(lang, {})[sh] = res; print(f"{lang} shard {sh} {sec:.0f}s elapsed {time.time()-t0:.0f}s", flush=True)
    final = {"system": "predictor_v2 (CPU only, LM off), " + ("SHIPPED predictor_data (contaminated)" if a.shipped else "trained on aac_train only"), "split": a.split, "languages": {}}
    for lang, shards in out.items():
        items = [r for sh in sorted(shards) for r in shards[sh]]; lit = sum(i[0] for i in items); pr = sum(i[1] for i in items)
        final["languages"][lang] = {"ksr5": round(100 * (lit - pr) / lit, 2), "items": len(items), "train_sentences": P2.get_model(lang).n_sentences}
        json.dump(items, open(f"{HERE}/results/per_item_v2{'_shipped' if a.shipped else ''}_{a.split}_{lang}.json", "w"))
    json.dump(final, open(f"{HERE}/results/v2{'_shipped' if a.shipped else ''}_{a.split}.json", "w"), indent=1); print(json.dumps(final["languages"]))
