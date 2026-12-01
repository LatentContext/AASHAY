"""Common suffix index (infini-gram idea): one suffix array over boundary-delimited training text; contexts capped at 0,2,5,11 or
unbounded (cap=None).  For each history the longest suffix (<= cap) with an eligible next symbol is used; successor counts are
normalised; back off when the denominator is zero.  Effective order and coverage are logged."""
import math
import pickle
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter

BOS, EOS = "<s>", "</s>"

class SuffixIndex:
    def __init__(self, sentences, max_ctx=None):
        """sentences: list of token lists (training only).  max_ctx bounds the stored suffix length (None = longest sentence)."""
        self.vocab = {BOS: 0, EOS: 1}
        seq = []
        for s in sentences:
            seq.append(0)
            for w in s: seq.append(self.vocab.setdefault(w, len(self.vocab)))
            seq.append(1)
        self.n = len(seq)
        longest = max((len(s) for s in sentences), default=0) + 3
        self.K = (max_ctx if max_ctx is not None else longest) + 1
        K = self.K
        sa = sorted(range(self.n), key=lambda i: tuple(seq[i:i + K]))
        self.seq = array("I", seq); self.sa = array("I", sa)       # 4 bytes per position instead of ~36 (list of int objects); identical behaviour
        self.uni = Counter(seq[i] for i in range(1, self.n))           # successor counts of the empty context
        self.inv = {i: w for w, i in self.vocab.items()}
        self._keys = None; self._cache = {}

    def save(self, path):
        """compact binary index (arrays as raw bytes + the vocabulary): loads in seconds on a phone instead of being rebuilt there"""
        with open(path, "wb") as f:
            pickle.dump({"vocab": self.vocab, "K": self.K, "n": self.n, "uni": dict(self.uni), "seq": self.seq.tobytes(), "sa": self.sa.tobytes()}, f, protocol=4)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f: d = pickle.load(f)
        self = cls.__new__(cls); self.vocab = d["vocab"]; self.K = d["K"]; self.n = d["n"]; self.uni = Counter(d["uni"])
        self.seq = array("I"); self.seq.frombytes(d["seq"]); self.sa = array("I"); self.sa.frombytes(d["sa"])
        self.inv = {i: w for w, i in self.vocab.items()}; self._keys = None; self._cache = {}
        return self

    def _range(self, ctx):
        """Suffix-array range of positions where ctx occurs (len(ctx)<=K-1)."""
        m = len(ctx); seq, sa = self.seq, self.sa
        key = lambda i: tuple(seq[i:i + m])
        lo = bisect_left(sa, tuple(ctx), key=key); hi = bisect_right(sa, tuple(ctx), key=key)
        return lo, hi

    def successors(self, history, cap=None):
        """-> (Counter of next-symbol ids, effective_order).  history: token list (BOS added by caller via BOS token)."""
        ids = [self.vocab.get(w, -1) for w in history]
        top = len(ids) if cap is None else min(cap, len(ids))
        top = min(top, self.K - 1)
        for m in range(top, 0, -1):
            ctx = ids[len(ids) - m:]
            if -1 in ctx: continue
            lo, hi = self._range(ctx)
            c = Counter(self.seq[self.sa[j] + m] for j in range(lo, hi) if self.sa[j] + m < self.n)
            if c: return c, m
        return self.uni, 0

    def _succ_ctx(self, ctx):
        """(Counter of next ids, total, distinct types) after the id-tuple ctx, cached.  Positions at the very end of the text have no successor."""
        r = self._cache.get(ctx)
        if r is None:
            m = len(ctx); lo, hi = self._range(list(ctx)); seq, sa, n = self.seq, self.sa, self.n
            c = Counter(seq[sa[j] + m] for j in range(lo, hi) if sa[j] + m < n)
            r = (c, sum(c.values()), len(c))
            if len(self._cache) > 300000: self._cache.clear()
            self._cache[ctx] = r
        return r

    def chain(self, history, cap=None):
        """Successor statistics of the nested suffixes of `history`, ascending order m=1..: [(m, Counter, total, types)].  Stops at the first
        order whose context is unseen (every longer context is then unseen too) or contains an unknown word."""
        ids = [self.vocab.get(w, -1) for w in history]
        top = min(len(ids) if cap is None else min(cap, len(ids)), self.K - 1); out = []
        for m in range(1, top + 1):
            ctx = tuple(ids[len(ids) - m:])
            if -1 in ctx: break
            c, tot, T = self._succ_ctx(ctx)
            if not tot: break
            out.append((m, c, tot, T))
        return out

    def interp_probs(self, history, words, cap=None, method="wb", D=0.75, add_k=0.5):
        """Probabilities of `words` after `history`, interpolating ALL supported suffix lengths up to cap instead of trusting the longest one.
        Lowest order = add-k unigram.  Each higher order m with context count c(h) and T(h) distinct successors:
          method 'wb' (Witten-Bell):        P_m(w) = (c(h,w) + T*P_{m-1}(w)) / (c(h) + T)
          method 'abs' (absolute discount): P_m(w) = (max(c(h,w)-D,0) + D*T*P_{m-1}(w)) / c(h)
        Returns (list of probabilities aligned with `words`, effective order = longest supported m)."""
        V = len(self.vocab) + 1; tu = sum(self.uni.values()); ids = [self.vocab.get(w, -1) for w in words]
        p = [(self.uni.get(i, 0) + add_k) / (tu + add_k * V) for i in ids]; order = 0
        for m, c, tot, T in self.chain(history, cap):
            order = m
            if method == "wb":
                z = tot + T; g = T / z; p = [c.get(i, 0) / z + g * q for i, q in zip(ids, p)]
            else:
                g = D * T / tot; p = [max(c.get(i, 0) - D, 0.0) / tot + g * q for i, q in zip(ids, p)]
        return p, order

    def prob_raw(self, history, word, cap=None):
        c, m = self.successors(history, cap)
        tot = sum(c.values()); wid = self.vocab.get(word, -1)
        return (c.get(wid, 0) / tot if tot else 0.0), m

    def dist(self, history, cap=None):
        c, m = self.successors(history, cap); tot = sum(c.values())
        return {self.inv[i]: n / tot for i, n in c.items()}, m

def perplexity(index, sentences, cap=None, lam=0.0, add_k=0.5, count_eos=True):
    """exp(-sum log p / scored symbols).  Symbols = word tokens (+ EOS if count_eos); history starts at BOS.
    lam=0 -> raw infini-gram (zero mass gives infinite PPL, reported via zero_rate).  lam>0 -> (1-lam)*raw + lam*add-k unigram."""
    V = len(index.vocab) + 1; tot_uni = sum(index.uni.values())
    ll = 0.0; n = zero = 0; orders = []
    for s in sentences:
        hist = [BOS]
        for w in list(s) + ([EOS] if count_eos else []):
            p, m = index.prob_raw(hist, w, cap)
            if lam: p = (1 - lam) * p + lam * ((index.uni.get(index.vocab.get(w, -1), 0) + add_k) / (tot_uni + add_k * V))
            n += 1; orders.append(m)
            if p <= 0: zero += 1; ll = float("-inf")
            elif ll != float("-inf"): ll += math.log(p)
            hist.append(w)
    return {"ppl": math.exp(-ll / n) if ll != float("-inf") else float("inf"), "symbols": n, "zero_rate": zero / n if n else 0.0,
            "mean_effective_order": sum(orders) / len(orders) if orders else 0.0, "cap": cap, "lam": lam}

def make_predictor(index, cap=None, lam=0.15, add_k=0.5, pool=300):
    """Word predictor for KSR: candidates = successors of the longest supported suffix, interpolated with the unigram so rarer
    words that match the prefix are reachable; filtered by prefix; best first.  For a typed prefix the unigram side is limited to the
    `pool` most frequent matching training words (as predictor_v2 does), found by bisect on the sorted vocabulary and cached."""
    from bisect import bisect_left
    V = len(index.vocab) + 1; tot_uni = sum(index.uni.values())
    sorted_words = sorted(w for w in index.vocab if w not in (BOS, EOS)); pcache = {}
    def pool_for(prefix):
        r = pcache.get(prefix)
        if r is None:
            lo = bisect_left(sorted_words, prefix); hi = bisect_left(sorted_words, prefix + "\uffff")
            ws = sorted_words[lo:hi]
            if len(ws) > pool: ws = sorted(ws, key=lambda w: -index.uni.get(index.vocab[w], 0))[:pool]
            r = pcache[prefix] = ws
        return r
    def pred(ctx, prefix, k):
        d, _ = index.dist([BOS] + ctx, cap)
        cand = set(w for w in d if w.startswith(prefix) and w not in (BOS, EOS)) | (set(pool_for(prefix)) if prefix else set())
        if not prefix: cand |= set(sorted(d, key=lambda w: -d[w])[:50])
        sc = {w: (1 - lam) * d.get(w, 0.0) + lam * ((index.uni.get(index.vocab[w], 0) + add_k) / (tot_uni + add_k * V)) for w in cand if w in index.vocab}
        return [w for w, _ in sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:k]]
    return pred

def perplexity_interp(index, sentences, cap=None, method="wb", D=0.75, add_k=0.5, count_eos=True):
    """Same units as perplexity() (word tokens + EOS, history from BOS) but every symbol gets mass from every supported order."""
    ll = 0.0; n = 0; orders = []
    for s in sentences:
        hist = [BOS]
        for w in list(s) + ([EOS] if count_eos else []):
            (p,), m = index.interp_probs(hist, [w], cap, method, D, add_k); ll += math.log(p); n += 1; orders.append(m); hist.append(w)
    return {"ppl": math.exp(-ll / n) if n else float("inf"), "symbols": n, "mean_effective_order": sum(orders) / len(orders) if orders else 0.0,
            "cap": cap, "method": method, "D": D}

def make_predictor_interp(index, cap=None, method="wb", D=0.75, add_k=0.5, pool=300, top=50):
    """Word predictor for KSR using interp_probs.  Candidates = prefix-matching successors seen at ANY supported order (top `top` per order
    when no prefix is typed) + the `pool` most frequent prefix-matching training words (or the `top` most frequent words with no prefix)."""
    from bisect import bisect_left
    sorted_words = sorted(w for w in index.vocab if w not in (BOS, EOS)); pcache = {}
    uni_top = [index.inv[i] for i, _ in index.uni.most_common(top + 2) if i > 1][:top]
    def pool_for(prefix):
        r = pcache.get(prefix)
        if r is None:
            lo = bisect_left(sorted_words, prefix); hi = bisect_left(sorted_words, prefix + "\uffff"); ws = sorted_words[lo:hi]
            if len(ws) > pool: ws = sorted(ws, key=lambda w: -index.uni.get(index.vocab[w], 0))[:pool]
            r = pcache[prefix] = ws
        return r
    def pred(ctx, prefix, k):
        hist = [BOS] + ctx; cand = set(pool_for(prefix)) if prefix else set(uni_top)
        for m, c, tot, T in index.chain(hist, cap):
            if prefix: cand.update(index.inv[i] for i in c if index.inv[i].startswith(prefix))
            else: cand.update(index.inv[i] for i, _ in c.most_common(top))
        cand = [w for w in cand if w not in (BOS, EOS) and w in index.vocab]
        probs, _ = index.interp_probs(hist, cand, cap, method, D, add_k)
        return [w for w, _ in sorted(zip(cand, probs), key=lambda x: (-x[1], x[0]))[:k]]
    return pred
