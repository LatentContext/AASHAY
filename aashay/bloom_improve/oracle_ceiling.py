"""Headroom of re-ranking: keystroke savings (KSR@5) on the DEVELOPMENT messages of one language when a perfect ranker orders the CPU shortlist (v3, train-only text) of size K, for several K;
plus coverage (share of word positions whose true word is in the shortlist at some typed-prefix length of 0, 1, 2 units).  CPU only.
   python3 -I oracle_ceiling.py LANG      ->  results/oracle_ceiling_dev_<LANG>.json"""
import json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
from aashay_lm import ksr, v3, text
P2 = v3.P2; lang = sys.argv[1]; COR = f"{AAS}/data/corpora/{lang}"
def rd(n): return [x.strip() for x in open(f"{COR}/{n}.txt", encoding="utf-8") if x.strip()] if os.path.exists(f"{COR}/{n}.txt") else []
t0 = time.time(); aac = rd("aac_train_whole") or rd("aac_train"); block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(n)}
gen = rd("general"); random.Random(5).shuffle(gen); big = rd("conversational") + gen[:200000] + aac + rd("aac_mt"); f = lambda L: [x for x in L if " ".join(P2.words_of(x, lang)) not in block]
mdl = v3.V3(lang, f(aac), f(big)); dev = rd("dev"); print(lang, "built", round(time.time() - t0), "s;", len(dev), "dev messages", flush=True)
KS = [5, 10, 20, 50, 100, 200]; cache = {}
def short(ctx, prefix):
    key = (tuple(ctx), prefix)
    if key not in cache: cache[key] = [w for _, w in mdl.rank([w for t in ctx for w in P2.words_of(t, lang)], "".join(P2.words_of(prefix, lang)) if prefix else "")[:max(KS)]]
    return cache[key]
def run(K, oracle):
    lit = cost = 0
    for msg in dev:
        words = msg.split(" ")
        def pred(ctx, prefix, k):
            lst = short(ctx, prefix)[:K]; w = words[len(ctx)]
            return ([w] + [x for x in lst if x != w])[:k] if (oracle and w in lst) else lst[:k]
        l, c = ksr.replay(msg, pred); lit += l; cost += c
    return round(100 * (lit - cost) / lit, 2)
out = {"lang": lang, "messages": len(dev), "cpu_only_ksr": run(5, False), "oracle_ksr_by_k": {}, "coverage": {}}
for K in KS: out["oracle_ksr_by_k"][K] = run(K, True); print(lang, "oracle K", K, out["oracle_ksr_by_k"][K], flush=True)
pos = 0; hit = {(u, K): 0 for u in (0, 1, 2) for K in (5, 50, 200)}
for msg in dev:
    words = msg.split(" ")
    for i, w in enumerate(words):
        wu = text.units(w); pos += 1
        for u in (0, 1, 2):
            if u >= len(wu): continue
            lst = short(words[:i], "".join(wu[:u]))
            for K in (5, 50, 200): hit[(u, K)] += int(w in lst[:K])
out["coverage"] = {f"typed{u}_top{K}": round(100 * hit[(u, K)] / pos, 1) for (u, K) in hit}; out["word_positions"] = pos
json.dump(out, open(f"{AAS}/results/oracle_ceiling_dev_{lang}.json", "w"), indent=1); print(json.dumps(out))
