"""Stage 3 smoke benchmark: same data, tokenizer, candidate budget (5), decoding and held-out lines for caps 0,2,5,11,unbounded.
Data = indic-generative-aac/backend/predictor_data/<lang>.txt (LEGACY fixture, not the frozen Aashay corpus).  Split: stable hash of the
line, 80% train / 20% test, exact test duplicates of train removed from test (reported).  Paired bootstrap, 10,000 replicates, seed 0."""
import hashlib, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from aashay_lm import suffix, ksr, text
ROOT = os.path.join(os.path.dirname(__file__), "..", "indic-generative-aac", "backend", "predictor_data")
CAPS = [0, 2, 5, 11, None]; name = lambda c: "inf" if c is None else str(c)
out = {"data": "legacy predictor_data (not frozen corpus)", "bootstrap": {"replicates": 10000, "seed": 0}, "languages": {}}
for lang in ("en", "hi", "mr", "gu"):
    lines = [l.strip() for l in open(os.path.join(ROOT, lang + ".txt"), encoding="utf-8") if l.strip()]
    lines = list(dict.fromkeys(text.nfc(l) for l in lines))
    h = lambda l: int(hashlib.sha256(l.encode()).hexdigest(), 16) % 5
    train = [l for l in lines if h(l) != 0]; test = [l for l in lines if h(l) == 0]
    tr_tok = [text.tokens(l) for l in train]; ix = suffix.SuffixIndex(tr_tok)
    te = [" ".join(text.tokens(l)) for l in test]; te = [t for t in te if t][:600]
    te_tok = [t.split() for t in te]; res = {"train_lines": len(train), "test_lines": len(te)}
    per_item = {}
    for cap in CAPS:
        pred = suffix.make_predictor(ix, cap=cap); t0 = time.perf_counter()
        items = [ksr.replay(t, pred) for t in te]; el = time.perf_counter() - t0
        per_item[name(cap)] = items
        lit = sum(i[0] for i in items); pr = sum(i[1] for i in items)
        raw = suffix.perplexity(ix, te_tok, cap=cap); fin = suffix.perplexity(ix, te_tok, cap=cap, lam=0.2)
        res[name(cap)] = {"ksr5": round(100 * (lit - pr) / lit, 2), "literal": lit, "prediction": pr, "ppl_raw": raw["ppl"], "zero_rate_raw": round(raw["zero_rate"], 4),
                          "ppl_interp_lam0.2": round(fin["ppl"], 2), "mean_effective_order": round(raw["mean_effective_order"], 2), "ms_per_ksr_item": round(1000 * el / len(te), 2)}
    rng = random.Random(0); n = len(te); base = per_item["inf"]
    for cap in CAPS[:-1]:
        o = per_item[name(cap)]; ds = []
        for _ in range(10000):
            idx = [rng.randrange(n) for _ in range(n)]
            L = sum(base[i][0] for i in idx); ds.append(100 * (L - sum(base[i][1] for i in idx)) / L - 100 * (L - sum(o[i][1] for i in idx)) / L)
        ds.sort(); res[name(cap)]["inf_minus_this_ksr_diff_ci95"] = [round(ds[250], 2), round(ds[9749], 2)]
    out["languages"][lang] = res
    print(lang, {k: (v["ksr5"], v["ppl_interp_lam0.2"]) for k, v in res.items() if isinstance(v, dict)})
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results", "caps_smoke.json"), "w"), indent=1, default=str)
