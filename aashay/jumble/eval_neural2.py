"""Phase J.7: evaluate the neural jumble solver (constrained beam search, neural.py) on the frozen dev or test jumbles.
Per item: top-1 exact match against the original sentence, top-k hit, valid (multiset) check, n-best with log-probs (kept for the later model-A + count-model combination).
Aggregates by language / mode (word|chunk) / tier; paired bootstrap against the count-model baseline (results/jumble_count_baseline per-item file) when evaluating the test split.
   python3 eval_neural2.py --adapter ../train/ckpt/jumble_v2/best_em.pt --split dev --beams 4 8 --max-items 400 --tag _v2dev"""
import argparse, json, os, random, sys, time, torch
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import neural
from aashay_lm import jumble as J
ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"])
ap.add_argument("--beams", nargs="+", type=int, default=[8]); ap.add_argument("--max-items", type=int, default=0); ap.add_argument("--batch", type=int, default=5); ap.add_argument("--device", default="cuda")
ap.add_argument("--inputs", choices=["shuffled", "identity", "near"], default="shuffled", help="identity: the input is already in the right order (stability); near: 1-2 adjacent swaps from it"); ap.add_argument("--tag", default=""); ap.add_argument("--keep-nbest", type=int, default=4); a = ap.parse_args()
S = neural.Solver(a.adapter, device=a.device); print("solver", S.info, flush=True)
def make_input(it, kind):
    g = list(it["gold"])
    if kind == "identity" or len(g) < 2: return g
    rnd = random.Random(it["id"])
    for _ in range(20):
        sh = g[:]
        for _ in range(rnd.choice((1, 2))): i = rnd.randrange(len(sh) - 1); sh[i], sh[i + 1] = sh[i + 1], sh[i]
        if sh != g: return sh
    return g
def pairwise(pred_words, gold_words):
    """fraction of word pairs in the same relative order as the gold sentence (Kendall-style partial credit); repeated words are matched left to right"""
    pos = {}
    for i, w in enumerate(gold_words): pos.setdefault(w, []).append(i)
    idx = []
    for w in pred_words:
        if w in pos and pos[w]: idx.append(pos[w].pop(0))
    n = len(idx); tot = n * (n - 1) // 2
    return 1.0 if tot == 0 else sum(1 for i in range(n) for j in range(i + 1, n) if idx[i] < idx[j]) / tot
def boot(x, y, reps=10000, seed=7):
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]; d.append(100 * (sum(x[i] for i in ix) - sum(y[i] for i in ix)) / n)
    d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
res = {"adapter": a.adapter, "info": S.info, "split": a.split, "languages": {}}; os.makedirs(f"{HERE}/../results", exist_ok=True)
for lang in a.langs:
    items = [json.loads(l) for l in open(f"{HERE}/data/{lang}_{a.split}.jsonl", encoding="utf-8")]
    if a.max_items: random.Random(3).shuffle(items); items = items[:a.max_items]
    if a.inputs != "shuffled":
        for it in items: it["jumbled"] = make_input(it, a.inputs)
    order = sorted(range(len(items)), key=lambda i: len(" ".join(items[i]["jumbled"]))); res["languages"][lang] = {}
    for beam in a.beams:
        t0 = time.time(); rows = [None] * len(items)
        for s in range(0, len(order), a.batch):
            idx = order[s:s + a.batch]
            try: outs = S.solve_batch([(items[i]["lang"], items[i]["jumbled"]) for i in idx], beam=beam, nret=min(beam, a.keep_nbest))
            except torch.cuda.OutOfMemoryError:                       # a long batch ran out of memory: free it and solve the items one by one
                torch.cuda.empty_cache(); outs = [S.solve_batch([(items[i]["lang"], items[i]["jumbled"])], beam=beam, nret=min(beam, a.keep_nbest))[0] for i in idx]; print("  (OOM: batch retried item by item)", flush=True)
            for i, o in zip(idx, outs):
                it = items[i]; texts = [t for t, _ in o]; want = Counter(" ".join(it["jumbled"]).split())
                order_ = neural.decompose(texts[0], it["jumbled"]); pu = [it["jumbled"][k] for k in order_] if order_ is not None else list(it["jumbled"])
                rows[i] = {"id": it["id"], "mode": it["mode"], "tier": it["tier"], "n": it["n_units"], "exact": texts[0].split() == it["text"].split(), "hit_k": any(t.split() == it["text"].split() for t in texts),
                           "valid": all(Counter(t.split()) == want for t in texts), "ned_units": J.metrics(pu, it["gold"])["ned"], "pairwise": pairwise(texts[0].split(), it["text"].split()),
                           "pred": texts[0], "nbest": [(t, round(sc, 3)) for t, sc in o]}
            if (s // a.batch) % 20 == 0: print(f"  {lang} beam {beam}: {s + len(idx)}/{len(items)} items, {time.time()-t0:.0f}s", flush=True)
        sec = time.time() - t0; n = len(rows); pct = lambda f, rs: round(100 * sum(map(f, rs)) / max(len(rs), 1), 2)
        r = {"items": n, "exact": pct(lambda x: x["exact"], rows), "hit_in_nbest": pct(lambda x: x["hit_k"], rows), "all_valid": pct(lambda x: x["valid"], rows), "ned_units": round(sum(x["ned_units"] for x in rows) / n, 4), "pairwise_order_acc": round(100 * sum(x["pairwise"] for x in rows) / n, 2), "s_per_item": round(sec / n, 3),
             "by_mode": {md: pct(lambda x: x["exact"], [x for x in rows if x["mode"] == md]) for md in ("word", "chunk")},
             "by_tier": {t: pct(lambda x: x["exact"], [x for x in rows if x["tier"] == t]) for t in ("tiny", "basic", "intermediate", "hard") if any(x["tier"] == t for x in rows)}}
        cb = f"{HERE}/data/per_item_count_beam_{lang}.json"
        if os.path.exists(cb) and not a.max_items:
            base = {b["id"]: b["count_beam"]["exact"] for b in json.load(open(cb))}
            if all(x["id"] in base for x in rows):
                r["count_model_exact"] = pct(lambda x: base[x["id"]], rows); r["minus_count_model_ci95"] = boot([x["exact"] for x in rows], [base[x["id"]] for x in rows])
        res["languages"][lang][f"beam{beam}"] = r; print(lang, f"beam{beam}", json.dumps(r, ensure_ascii=False), flush=True)
        json.dump(rows, open(f"{HERE}/../results/per_item_jumble_neural{a.tag}_{a.split}_{lang}_beam{beam}.json", "w"), ensure_ascii=False)
json.dump(res, open(f"{HERE}/../results/jumble_neural{a.tag}_{a.split}.json", "w"), indent=1, ensure_ascii=False)
