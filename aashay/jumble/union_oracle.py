"""How much of the gold order do the two search procedures find TOGETHER?  (DEV, CPU only.)  For every dev item: is the original sentence in the neural solver's saved n-best, in the n-gram beam's final beam,
or in either?  A large union gain over the neural n-best alone would justify scoring both pools with the neural model and the n-gram model together.
   python3 -I union_oracle.py --lang en --tag _v2 --neural-beam 8 --beam 32 [--extra aac_mt]"""
import argparse, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
from aashay_lm import suffix, jumble, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True); ap.add_argument("--tag", default="_v2"); ap.add_argument("--neural-beam", type=int, default=8); ap.add_argument("--beam", type=int, default=32)
ap.add_argument("--extra", default="aac_mt"); ap.add_argument("--general", type=int, default=100000); a = ap.parse_args(); lang = a.lang
COR = os.path.join(HERE, "..", "data", "corpora"); RES = os.path.join(HERE, "..", "results")
def rd(name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(n)}; gen = rd("general"); random.Random(5).shuffle(gen)
sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in rd("aac_train") + rd("conversational") + gen[:a.general] + [x for n in filter(None, a.extra.split(",")) for x in rd(n)]) if s and s not in block]
ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); lp = jumble.unit_logp_interp(ix, cap=5, D=0.95)
items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{HERE}/data/{lang}_dev.jsonl", encoding="utf-8")}
rows = json.load(open(f"{RES}/per_item_jumble_neural{a.tag}_dev_{lang}_beam{a.neural_beam}.json", encoding="utf-8")); n = len(rows); hn = hc = hu = top1c = 0
for r in rows:
    it = items[r["id"]]; gold = it["text"].split(); neu = [c[0].split() for c in r["nbest"]]
    cand = jumble.beam(lp, list(it["jumbled"]), a.beam, ctx=5, nbest=True); cnt = [" ".join(o).split() for _, o in cand]
    g_n = gold in neu; g_c = gold in cnt; hn += g_n; hc += g_c; hu += g_n or g_c; top1c += bool(cnt) and cnt[0] == gold
print(json.dumps({"lang": lang, "items": n, "neural_nbest_has_gold": round(100 * hn / n, 2), "count_final_beam_has_gold": round(100 * hc / n, 2), "either": round(100 * hu / n, 2), "count_top1": round(100 * top1c / n, 2), "neural_beam": a.neural_beam, "count_beam": a.beam}))
