"""Does the segmentation of the English training text matter for the CPU predictor v2 (the production predictor, trained on train text only)?  Keystroke savings (KSR@5) on the development messages when v2 is trained on
 (a) aac_train.txt  = English messages split into sentences (what every English CPU and adapter result of the new pipeline used)  and
 (b) aac_train_whole.txt = whole messages, as the evaluation messages and the original experiments.   CPU only.
   python3 -I cpu_whole_vs_split.py     ->  results/cpu_whole_vs_split_dev_en.json"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, ".."))
sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
import predictor_v2 as P2
from aashay_lm import ksr
COR = f"{AAS}/data/corpora/en"
def rd(n): return [x.strip() for x in open(f"{COR}/{n}.txt", encoding="utf-8") if x.strip()]
dev = rd("dev"); res = {"messages": len(dev)}; per = {}
for name in ("aac_train", "aac_train_whole"):
    sents = [t for t in (" ".join(P2.words_of(x, "en")) for x in rd(name)) if t]; mdl = P2.LangModel("en", sents); cache = {}
    def pred(ctx, prefix, k, mdl=mdl, cache=cache):
        key = (tuple(ctx), prefix)
        if key not in cache: cache[key] = [w for _, w in mdl.rank(list(ctx), prefix)[:50]]
        return cache[key][:k]
    items = [ksr.replay(m, pred) for m in dev]; per[name] = items; lit = sum(i[0] for i in items); cost = sum(i[1] for i in items)
    res[name] = {"train_lines": len(sents), "ksr5": round(100 * (lit - cost) / lit, 2)}; print(name, res[name], flush=True)
rnd = random.Random(7); n = len(dev); d = []
for _ in range(3000):
    ix = [rnd.randrange(n) for _ in range(n)]; f = lambda L: 100 * (sum(L[i][0] for i in ix) - sum(L[i][1] for i in ix)) / sum(L[i][0] for i in ix); d.append(f(per["aac_train_whole"]) - f(per["aac_train"]))
d.sort(); res["whole_minus_split_ksr_ci95"] = [round(d[int(.025 * 3000)], 2), round(d[int(.975 * 3000) - 1], 2)]; res["whole_minus_split_ksr"] = round(res["aac_train_whole"]["ksr5"] - res["aac_train"]["ksr5"], 2)
json.dump(res, open(f"{AAS}/results/cpu_whole_vs_split_dev_en.json", "w"), indent=1); print(json.dumps(res))
