"""Word-order recovery (unjumble): rank orderings of a token multiset by cumulative conditional log-likelihood with one declared EOS
policy (EOS scored at the end).  Expands only tokens still available (remaining multiset counts)."""
import itertools, math
from collections import Counter

def score_order(logp_next, order):
    """logp_next(prefix_tuple, token) -> log prob.  Sum over tokens plus EOS (token None)."""
    s, pre = 0.0, ()
    for t in order: s += logp_next(pre, t); pre += (t,)
    return s + logp_next(pre, None)

def beam(logp_next, tokens, width=8, ctx=None, nbest=False):
    """Beam search over orderings with remaining-multiset constraint. width=1 is greedy. Returns best order (tuple); nbest=True returns the whole final beam instead, as [(score incl. sentence end, order)] best first.
    ctx=N turns on hypothesis recombination for scoring functions that look at no more than the last N words: two hypotheses with the same remaining units and the same last N words have
    exactly the same future, so only the better one is kept and the beam holds `width` genuinely different futures (more accuracy per unit of time; exact when width >= the number of distinct futures)."""
    frontier = [(0.0, (), Counter(tokens))]
    for _ in range(len(tokens)):
        nxt = {} if ctx else []
        for sc, pre, rem in frontier:
            for t in [t for t, n in rem.items() if n > 0]:
                r = rem.copy(); r[t] -= 1; cand = (sc + logp_next(pre, t), pre + (t,), r)
                if not ctx: nxt.append(cand); continue
                key = (tuple(sorted((k, v) for k, v in r.items() if v)), tuple(w for u in cand[1] for w in u.split())[-ctx:]); old = nxt.get(key)
                if old is None or (-cand[0], cand[1]) < (-old[0], old[1]): nxt[key] = cand
        nxt = sorted(nxt.values() if ctx else nxt, key=lambda x: (-x[0], x[1])); frontier = nxt[:width]
    key = lambda x: (x[0] + logp_next(x[1], None), tuple(-ord(c[0]) if c else 0 for c in x[1]))
    if nbest: return [(key(x)[0], x[1]) for x in sorted(frontier, key=key, reverse=True)]
    return max(frontier, key=key)[1]

def exhaustive(logp_next, tokens):
    """Exact best order by enumerating unique permutations (short sequences only)."""
    best, bs = None, -math.inf
    for p in sorted(set(itertools.permutations(tokens))):
        s = score_order(logp_next, p)
        if s > bs: best, bs = p, s
    return best

def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]

def metrics(pred, gold, alternatives=()):
    """exact match (canonical and alternative-aware), normalised token edit distance, multiset violation."""
    pred, gold = tuple(pred), tuple(gold)
    return {"exact": pred == gold, "exact_alt": pred == gold or pred in {tuple(a) for a in alternatives},
            "ned": edit_distance(pred, gold) / max(len(gold), 1), "multiset_violation": Counter(pred) != Counter(gold)}

def suffix_logp(index, cap=None, lam=0.15, add_k=0.5):
    from .suffix import BOS, EOS
    V = len(index.vocab) + 1; tot = sum(index.uni.values())
    def f(prefix, tok):
        w = EOS if tok is None else tok
        p, _ = index.prob_raw([BOS] + list(prefix), w, cap)
        p = (1 - lam) * p + lam * ((index.uni.get(index.vocab.get(w, -1), 0) + add_k) / (tot + add_k * V))
        return math.log(p)
    return f

def unit_logp_interp(index, cap=5, D=0.95):
    """logp_next(prefix_units, unit) for jumble.beam over UNITS (a unit may be several words, scored word by word), using the absolute-discount interpolation of
    every supported context length (SuffixIndex.interp_probs); unit=None scores the sentence end.  Measured on the frozen dev jumbles: +4.9..+10.6 exact match
    over the longest-match estimator, 4-20x faster.  Word probabilities depend only on the last `cap` words (BOS included), so they are memoised on that window."""
    from .suffix import BOS, EOS
    memo = {}
    def lp(hist, w):
        key = (tuple(([BOS] + hist)[-cap:]), w); v = memo.get(key)
        if v is None:
            if len(memo) > 2000000: memo.clear()
            v = memo[key] = math.log(index.interp_probs([BOS] + hist, [w], cap, "abs", D)[0][0])
        return v
    def f(prefix, unit):
        hist = [w for u in prefix for w in u.split()]
        if unit is None: return lp(hist, EOS)
        s = 0.0
        for w in unit.split():
            s += lp(hist, w); hist.append(w)
        return s
    return f
