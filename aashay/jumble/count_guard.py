"""Keep-the-input guard for the CPU-only (n-gram) jumble solver, DEV only.  Same rule as identity_guard.py, but the solver here is the n-gram beam search itself (the engine on the phone):
return the INPUT order when its n-gram score is at most delta nats below the best order the search found.
   python3 -I count_guard.py --lang hi [--beam 32] [--extra aac_mt] [--max-items 600]      one language per call (about 0.3 s per search); writes results/count_guard_<lang>.json
   python3 -I count_guard.py --summary                                                      reads the four files, prints the table and the delta with the best expected exact match
Inputs per dev item: shuffled (as in the benchmark), already in order, 1-2 adjacent swaps from the order (same construction as eval_neural2.py --inputs near).  The per-item scores are stored,
so any delta can be evaluated afterwards.  Expected exact match uses an ASSUMED mix of inputs (--p-identity, --p-near; default 0.15 / 0.15)."""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
ap = argparse.ArgumentParser(); ap.add_argument("--lang"); ap.add_argument("--beam", type=int, default=32); ap.add_argument("--extra", default="aac_mt"); ap.add_argument("--general", type=int, default=100000)
ap.add_argument("--max-items", type=int, default=600); ap.add_argument("--summary", action="store_true"); ap.add_argument("--p-identity", type=float, default=0.15); ap.add_argument("--p-near", type=float, default=0.15)
ap.add_argument("--deltas", nargs="+", type=float, default=[-1, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]); a = ap.parse_args()
RES = os.path.join(HERE, "..", "results"); COR = os.path.join(HERE, "..", "data", "corpora")
if a.summary:
    data = {l: json.load(open(f"{RES}/count_guard_{l}.json")) for l in ["en", "hi", "mr", "gu"] if os.path.exists(f"{RES}/count_guard_{l}.json")}
    w = {"shuffled": 1 - a.p_identity - a.p_near, "identity": a.p_identity, "near": a.p_near}; best = None
    def em(rows, d): return 100 * sum((r["exact_in"] if (d >= 0 and r["s_in"] >= r["s_best"] - d) else r["exact_best"]) for r in rows) / len(rows)
    for d in a.deltas:
        m = {s: sum(em(data[l]["sets"][s], d) for l in data) / len(data) for s in w}; e = sum(w[s] * m[s] for s in w)
        print(f"delta {d:4}: shuffled {m['shuffled']:.2f} identity {m['identity']:.2f} near {m['near']:.2f} | expected exact {e:.2f}   (languages: {','.join(data)})")
        if best is None or e > best[0]: best = (e, d)
    print("BEST delta", best[1]); sys.exit(0)
from aashay_lm import suffix, jumble, v3
P2 = v3.P2; lang = a.lang
def rd(name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def near_input(it):
    g = list(it["gold"])
    if len(g) < 2: return g
    rnd = random.Random(it["id"])
    for _ in range(20):
        sh = g[:]
        for _ in range(rnd.choice((1, 2))): i = rnd.randrange(len(sh) - 1); sh[i], sh[i + 1] = sh[i + 1], sh[i]
        if sh != g: return sh
    return g
block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(n)}; gen = rd("general"); random.Random(5).shuffle(gen)
sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in rd("aac_train") + rd("conversational") + gen[:a.general] + [x for n in filter(None, a.extra.split(",")) for x in rd(n)]) if s and s not in block]
ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); lp = jumble.unit_logp_interp(ix, cap=5, D=0.95)
items = [json.loads(l) for l in open(f"{HERE}/data/{lang}_dev.jsonl", encoding="utf-8")]; random.Random(3).shuffle(items); items = items[:a.max_items]
makers = {"shuffled": lambda it: it["jumbled"], "identity": lambda it: it["gold"], "near": near_input}; out = {"lang": lang, "beam": a.beam, "extra": a.extra, "sets": {}}; t0 = time.time()
for name, make in makers.items():
    rows = []
    for it in items:
        inp = list(make(it)); gold = it["text"].split(); best = jumble.beam(lp, inp, a.beam, ctx=5)
        rows.append({"s_in": jumble.score_order(lp, tuple(inp)), "s_best": jumble.score_order(lp, tuple(best)), "exact_in": " ".join(inp).split() == gold, "exact_best": " ".join(best).split() == gold})
    out["sets"][name] = rows; print(lang, name, len(rows), f"{time.time() - t0:.0f}s", "exact (guard off)", round(100 * sum(r["exact_best"] for r in rows) / len(rows), 2), flush=True)
json.dump(out, open(f"{RES}/count_guard_{lang}.json", "w"))
