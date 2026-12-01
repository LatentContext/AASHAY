"""CPU candidate pool from the n-gram search: the final beam (top --keep orders) of the n-gram beam search for every item of a split.  These are merged with the neural solver's n-best by
score_pool.py (neural scores for every candidate) and combine_nbest.py --pool (joint choice).  The index is the one combine_nbest.py uses (dev and test sentences blocked).
   python3 -I count_nbest.py --lang hi --split dev [--beam 32] [--keep 16] [--extra aac_mt]        writes results/per_item_count_nbest_<split>_<lang>.json  {id: [[sentence, ngram_logprob], ...]}"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
from aashay_lm import suffix, jumble, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True); ap.add_argument("--split", choices=["dev", "test"], required=True); ap.add_argument("--beam", type=int, default=32); ap.add_argument("--keep", type=int, default=16)
ap.add_argument("--extra", default="aac_mt"); ap.add_argument("--general", type=int, default=100000); a = ap.parse_args(); lang = a.lang
COR = os.path.join(HERE, "..", "data", "corpora"); RES = os.path.join(HERE, "..", "results")
def rd(name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(n)}; gen = rd("general"); random.Random(5).shuffle(gen)
sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in rd("aac_train") + rd("conversational") + gen[:a.general] + [x for n in filter(None, a.extra.split(",")) for x in rd(n)]) if s and s not in block]
ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); lp = jumble.unit_logp_interp(ix, cap=5, D=0.95)
out = {}; t0 = time.time(); items = [json.loads(l) for l in open(f"{HERE}/data/{lang}_{a.split}.jsonl", encoding="utf-8")]
for k, it in enumerate(items):
    cand = jumble.beam(lp, list(it["jumbled"]), a.beam, ctx=5, nbest=True)[:a.keep]; out[it["id"]] = [[" ".join(o), round(sc, 4)] for sc, o in cand]
    if k % 200 == 0: print(lang, a.split, f"{k}/{len(items)}", f"{time.time() - t0:.0f}s", flush=True)
json.dump(out, open(f"{RES}/per_item_count_nbest_{a.split}_{lang}.json", "w"), ensure_ascii=False); print("done", lang, a.split, len(out), f"{time.time() - t0:.0f}s")
