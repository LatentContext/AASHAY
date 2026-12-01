import itertools, math, os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aashay_lm import ksr, suffix, jumble, text

def test_hand_counted_ksr_path():
    # "i want water": literal 12 units. i: suggested at once (1). want: 'w' then select (2). water: 'w','a' then select (3). Total 6 -> 50.0
    def pred(ctx, prefix, k):
        table = {((), ""): ["i"], ((), "w"): [], (("i",), "w"): ["want"], (("i", "want"), "w"): ["want"], (("i", "want"), "wa"): ["want", "water"]}
        return table.get((tuple(ctx), prefix), [])
    tr = []
    lit, cost = ksr.replay("i want water", pred, trace=tr)
    assert (lit, cost) == (12, 6)
    assert ksr.ksr(["i want water"], pred)["ksr"] == 50.0
    assert [t["rank"] for t in tr] == [1, 1, 2]

def test_no_predictions_is_zero_ksr():
    r = ksr.ksr(["a bc"], lambda c, p, k: [])
    assert r["ksr"] == 0.0 and r["literal"] == r["prediction"] == 4

def test_indic_grapheme_units():
    assert len(text.units("क्षमा")) == 2          # क्ष (virama conjunct) + मा
    assert len(text.units("क्षमा", "codepoint")) == 5
    assert text.tokens("मुझे  पानी, चाहिए!") == ["मुझे", "पानी", "चाहिए"]

SENT = [s.split() for s in ["i want water", "i want tea", "i need water", "we want water", "i want to go home", "we need to go home"]]

def test_suffix_counts_and_caps():
    ix = suffix.SuffixIndex(SENT)
    c, m = ix.successors([suffix.BOS, "i", "want"], cap=None)
    assert m == 3 and {ix.inv[i]: n for i, n in c.items()} == {"water": 1, "tea": 1, "to": 1}
    c, m = ix.successors([suffix.BOS, "i", "want"], cap=0)
    assert m == 0
    c, m = ix.successors(["we", "want"], cap=2)       # "we want" -> water
    assert m == 2 and ix.inv[next(iter(c))] == "water"
    c, m = ix.successors(["zzz", "want"], cap=None)   # unseen leading token: falls back to "want"
    assert m == 1

def brute_prob(sents, hist, w, cap):
    """independent brute-force longest-suffix estimator"""
    flat = [[suffix.BOS] + s + [suffix.EOS] for s in sents]
    top = len(hist) if cap is None else min(cap, len(hist))
    for m in range(top, 0, -1):
        ctx = hist[len(hist) - m:]; cnt = {}
        for s in flat:
            for i in range(len(s) - m):
                if s[i:i + m] == ctx: cnt[s[i + m]] = cnt.get(s[i + m], 0) + 1
        if cnt: return cnt.get(w, 0) / sum(cnt.values())
    return None

def test_suffix_matches_brute_force():
    ix = suffix.SuffixIndex(SENT); rng = random.Random(1); vocab = [w for w in ix.vocab]
    for _ in range(200):
        hist = [suffix.BOS] + [rng.choice(vocab[2:]) for _ in range(rng.randint(0, 4))]; w = rng.choice(vocab)
        cap = rng.choice([None, 2, 5])
        b = brute_prob(SENT, hist, w, cap)
        if b is not None: assert abs(ix.prob_raw(hist, w, cap)[0] - b) < 1e-12

def test_perplexity_raw_zero_and_interpolated_finite():
    ix = suffix.SuffixIndex(SENT)
    r = suffix.perplexity(ix, [["we", "want", "tea"]], cap=None)     # "we want tea" never seen -> zero mass
    assert r["zero_rate"] > 0 and r["ppl"] == float("inf")
    r2 = suffix.perplexity(ix, [["we", "want", "tea"]], cap=None, lam=0.2)
    assert math.isfinite(r2["ppl"])

def brute_interp(sents, hist, w, cap, method, D=0.75, add_k=0.5):
    """Recursive interpolation computed from raw n-gram counts of the token lists (no suffix array)."""
    toks = [t for s in sents for t in (["<s>"] + s + ["</s>"])]; vocab = set(toks); V = len(vocab) + 1
    uni = {x: sum(1 for t in toks[1:] if t == x) for x in vocab}; tu = sum(uni.values())
    p = (uni.get(w, 0) + add_k) / (tu + add_k * V); h = ["<s>"] + hist
    for m in range(1, min(len(h), cap if cap is not None else len(h)) + 1):
        ctx = h[len(h) - m:]; nxt = [toks[i + m] for i in range(len(toks) - m) if toks[i:i + m] == ctx]
        if not nxt: break
        tot = len(nxt); T = len(set(nxt)); c = nxt.count(w)
        p = (c + T * p) / (tot + T) if method == "wb" else (max(c - D, 0) + D * T * p) / tot
    return p

def test_interpolated_estimator_matches_brute_force_and_sums_to_one():
    ix = suffix.SuffixIndex(SENT)
    words = sorted(w for w in ix.vocab) + ["zzz"]
    for method in ("wb", "abs"):
        for cap in (1, 2, 5, None):
            for hist in ([], ["i"], ["i", "want"], ["we", "need", "to", "go"], ["i", "zzz"]):
                got, _ = ix.interp_probs(["<s>"] + hist, words, cap, method)   # the index takes BOS from the caller
                for w, g in zip(words, got):
                    assert abs(g - brute_interp(SENT, hist, w, cap, method)) < 1e-12, (method, cap, hist, w)
                assert 0.99 < sum(got) < 1.01 + 1e-9, (method, cap, hist, sum(got))   # unknown-word mass is the only leak

def test_interpolation_never_zero_and_perplexity_finite():
    ix = suffix.SuffixIndex(SENT)
    r = suffix.perplexity_interp(ix, [["i", "want", "tea", "now"]], cap=5)
    assert r["ppl"] < float("inf") and r["symbols"] == 5

def test_beam_matches_exhaustive_on_short_sequences():
    ix = suffix.SuffixIndex(SENT); lp = jumble.suffix_logp(ix, cap=None)
    for s in SENT:
        toks = list(s); sh = toks[::-1]
        ex = jumble.exhaustive(lp, sh)
        assert jumble.score_order(lp, jumble.beam(lp, sh, 16)) >= jumble.score_order(lp, ex) - 1e-9
        assert sorted(jumble.beam(lp, sh, 4)) == sorted(toks)        # multiset preserved
    m = jumble.metrics(("b", "a"), ("a", "b"), alternatives=[("b", "a")])
    assert not m["exact"] and m["exact_alt"] and m["ned"] == 1.0

def test_vendored_predictor_v2_is_byte_identical_to_the_backend_copy():
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__)); a = os.path.join(here, "..", "aashay_lm", "predictor_v2.py"); b = os.path.join(here, "..", "..", "indic-generative-aac", "backend", "predictor_v2.py")
    if os.path.exists(b):                                          # absent in a source distribution
        assert hashlib.sha256(open(a, "rb").read()).hexdigest() == hashlib.sha256(open(b, "rb").read()).hexdigest(), "vendored predictor_v2.py drifted from the backend copy: re-copy it"

def test_beam_recombination_is_exact_for_a_wide_beam_and_keeps_the_multiset():
    rnd = random.Random(4)
    for _ in range(40):
        n = rnd.randint(2, 6); toks = [rnd.choice("abcd") for _ in range(n)]; ctx = rnd.choice([1, 2, 3]); table = {}
        def lp(prefix, tok, table=table, ctx=ctx):                     # a scorer that looks only at the last `ctx` words: the case recombination is exact for
            key = (tuple(w for u in prefix for w in u.split())[-ctx:], tok)
            if key not in table: table[key] = -5 * rnd.random()
            return table[key]
        ex = jumble.exhaustive(lp, toks)
        assert abs(jumble.score_order(lp, jumble.beam(lp, toks, 5000, ctx=ctx)) - jumble.score_order(lp, ex)) < 1e-9
        assert sorted(jumble.beam(lp, toks, 2, ctx=ctx)) == sorted(toks)

def test_unit_logp_interp_memo_matches_the_direct_computation():
    ix = suffix.SuffixIndex(SENT); f = jumble.unit_logp_interp(ix, cap=5, D=0.95)
    for _ in range(2):                                                 # the second pass is answered from the memo
        for s in SENT:
            for k in range(len(s) + 1):
                hist = list(s[:k]); want = suffix.EOS if k == len(s) else s[k]
                direct = math.log(ix.interp_probs([suffix.BOS] + hist, [want], 5, "abs", 0.95)[0][0])
                got = f(tuple(hist), None) if k == len(s) else f(tuple(hist), want)
                assert abs(got - direct) < 1e-12, (hist, want)
