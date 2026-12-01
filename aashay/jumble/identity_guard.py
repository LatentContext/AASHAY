"""Keep-the-input guard for the word-order solver (CPU only, applied after the solver; DEV only).
Problem: when the user's chips are already in a good order the solver should leave them alone.  A solver trained only on shuffled input changes an already-ordered sentence about half the time
(results/jumble_neural_v2identity_dev.json).  Rule tested here:  return the INPUT order instead of the solver's best answer whenever the n-gram model finds the input at most delta nats less
fluent than that answer   (ng(input) >= ng(best) - delta).  delta = -1 means the guard is off.
Three situations are scored with the same delta: shuffled input (the normal case; the guard must not cost accuracy there), input already in order, input 1-2 adjacent swaps from the order.
   python3 -I identity_guard.py --tag _v2 --beam 8 --id-tag _v2identity --near-tag _v2near --sub-beam 4 --extra aac_mt
Reads the per-item n-best files of eval_neural2.py and the weights chosen by combine_nbest.py (results/jumble_combined<tag>_beam<beam>.json); writes results/identity_guard<tag>.json.
The single delta shared by all languages maximises the expected exact match (macro average over languages) for an ASSUMED mix of inputs: --p-identity already in order, --p-near nearly in order, the rest shuffled
(defaults 0.15 / 0.15; the break-even share of already-ordered inputs is printed, so the assumption can be judged).  Strict exact match against the original sentence undercounts the guard's benefit: the sentences it
keeps instead of the solver's answer are often valid orders too."""
import argparse, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
from aashay_lm import suffix, jumble, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_v2"); ap.add_argument("--beam", type=int, default=8); ap.add_argument("--id-tag", default="_v2identity"); ap.add_argument("--near-tag", default="_v2near")
ap.add_argument("--sub-beam", type=int, default=4); ap.add_argument("--extra", default=""); ap.add_argument("--general", type=int, default=100000); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"])
ap.add_argument("--deltas", nargs="+", type=float, default=[-1, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 14]); ap.add_argument("--p-identity", type=float, default=0.15); ap.add_argument("--p-near", type=float, default=0.15); a = ap.parse_args(); a.deltas = [float(d) for d in a.deltas]
COR = os.path.join(HERE, "..", "data", "corpora"); RES = os.path.join(HERE, "..", "results")
def rd(lang, name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def near_input(it):                                              # the same construction as eval_neural2.py --inputs near
    g = list(it["gold"])
    if len(g) < 2: return g
    rnd = random.Random(it["id"])
    for _ in range(20):
        sh = g[:]
        for _ in range(rnd.choice((1, 2))): i = rnd.randrange(len(sh) - 1); sh[i], sh[i + 1] = sh[i + 1], sh[i]
        if sh != g: return sh
    return g
comb = json.load(open(f"{RES}/jumble_combined{a.tag}_beam{a.beam}.json")); out = {"tag": a.tag, "deltas": a.deltas, "languages": {}}
for lang in a.langs:
    lam = comb["languages"][lang]["chosen_lam_ng_lm"][0]
    block = {" ".join(P2.words_of(x, lang)) for n in ("dev", "test") for x in rd(lang, n)}; gen = rd(lang, "general"); random.Random(5).shuffle(gen)
    sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in rd(lang, "aac_train") + rd(lang, "conversational") + gen[:a.general] + [x for n in filter(None, a.extra.split(",")) for x in rd(lang, n)]) if s and s not in block]
    ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); f = jumble.unit_logp_interp(ix, cap=5, D=0.95); cache = {}
    def ng(text):
        if text not in cache: cache[text] = f((), text) + f((text,), None)
        return cache[text]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{HERE}/data/{lang}_dev.jsonl", encoding="utf-8")}
    sets = {"shuffled": (f"{RES}/per_item_jumble_neural{a.tag}_dev_{lang}_beam{a.beam}.json", lambda it: it["jumbled"]), "identity": (f"{RES}/per_item_jumble_neural{a.id_tag}_dev_{lang}_beam{a.sub_beam}.json", lambda it: it["gold"]),
            "near": (f"{RES}/per_item_jumble_neural{a.near_tag}_dev_{lang}_beam{a.sub_beam}.json", near_input)}
    res = {d: {} for d in a.deltas}
    for name, (path, make) in sets.items():
        if not os.path.exists(path): print(lang, name, "missing", path); continue
        rows = json.load(open(path, encoding="utf-8")); stat = {d: 0 for d in a.deltas}; kept = {d: 0 for d in a.deltas}
        for r in rows:
            it = items[r["id"]]; cs = r["nbest"]; best = max(cs, key=lambda c: c[1] + lam * ng(c[0]))[0]; inp = " ".join(make(it)); gold = it["text"].split()
            for d in a.deltas:
                keep = d >= 0 and ng(inp) >= ng(best) - d; ans = inp if keep else best; stat[d] += ans.split() == gold; kept[d] += keep and inp != best
        for d in a.deltas: res[d][name] = round(100 * stat[d] / len(rows), 2); res[d][name + "_kept_input_pct"] = round(100 * kept[d] / len(rows), 1)
    out["languages"][lang] = {str(d): v for d, v in res.items()}; print(lang, "lam_ng", lam)
    for d in a.deltas: print(f"   delta {d:5}: " + "  ".join(f"{k} {v}" for k, v in res[d].items() if not k.endswith("pct")) + "   (input kept instead of the answer: " + ", ".join(f"{k[:-15]} {v}%" for k, v in res[d].items() if k.endswith("pct")) + ")", flush=True)
off = {l: out["languages"][l]["-1.0"] for l in out["languages"]}; best = None; w = {"shuffled": 1 - a.p_identity - a.p_near, "identity": a.p_identity, "near": a.p_near}; out["assumed_mix"] = w
def macro(d): k = str(float(d)); return {s: sum(out["languages"][l][k][s] for l in out["languages"]) / len(out["languages"]) for s in w}
m0 = macro(-1)
for d in a.deltas:
    m = macro(d); score = sum(w[s] * m[s] for s in w); base = sum(w[s] * m0[s] for s in w); out.setdefault("macro", {})[str(d)] = {**{s: round(m[s], 2) for s in m}, "expected_exact": round(score, 2)}
    print(f"macro delta {d:5}: shuffled {m['shuffled']:.2f} identity {m['identity']:.2f} near {m['near']:.2f} | expected exact under the assumed mix {score:.2f} (guard off {base:.2f})")
    if best is None or score > best[0]: best = (score, d, m)
# share of already-ordered inputs at which the chosen delta stops paying (shuffled share = 1 - p, near ignored)
d_ = best[1]; m = macro(d_); gain_id = m["identity"] - m0["identity"]; loss_sh = m0["shuffled"] - m["shuffled"]; out["break_even_share_already_ordered"] = round(loss_sh / (loss_sh + gain_id), 3) if gain_id > 0 else None
out["chosen_delta"] = best[1]; out["chosen_macro"] = {s: round(v, 2) for s, v in best[2].items()}; out["guard_off_macro"] = {s: round(v, 2) for s, v in m0.items()}
print("CHOSEN delta", best[1], out["chosen_macro"], "| guard off", out["guard_off_macro"], "| break-even share of already-ordered inputs", out["break_even_share_already_ordered"]); json.dump(out, open(f"{RES}/identity_guard{a.tag}.json", "w"), indent=1)
