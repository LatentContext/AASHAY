"""Next-word / word-completion predictor v3 (CPU, opt-in).  Same ranking recipe as predictor_v2 plus what the large corpora add:
  A  = predictor_v2.LangModel on the in-domain AAC sentences (infinity-gram trie with back-off, character 12-gram, sentence memory);
  G  = interpolated suffix model (absolute discount) on the enlarged conversational + general text  (aashay_lm.suffix.SuffixIndex.interp_probs);
  word probability  P(w|h) = conf(h) * P_A(w|h) + (1 - conf(h)) * P_G(w|h),  conf = c/(c+T) of the longest AAC context seen (hierarchical back-off:
  trust the AAC statistics where they have evidence, fall back to the large model where they have none);
  candidates = top-N words matching the typed prefix by mixed frequency (AAC count * rep + large-text count; the big vocabulary rescues the 3-13 % of words
  that are unseen in AAC training) + words that followed the context in A or G + (optional) predictor_v2's character-beam completions;
  final score = w_inf * word probability (normalised over candidates) + (1 - w_inf) * character 12-gram softmax, as in predictor_v2.
Everything that ranks words uses TRAIN-side text only."""
import heapq, importlib, math, os, sys
from bisect import bisect_left
HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from . import predictor_v2 as P2          # vendored, byte-identical copy of indic-generative-aac/backend/predictor_v2.py (tests/test_harness.py checks this)
except ImportError:                           # a checkout without the vendored copy
    sys.path.insert(0, os.path.join(HERE, "..", "..", "indic-generative-aac", "backend"))
    P2 = importlib.import_module("predictor_v2")
from . import suffix
BOS, EOS = suffix.BOS, suffix.EOS
DEFAULT = {"rep": 12, "w_inf": 0.7, "g_cap": 3, "D": 0.95, "pool_n": 300, "succ_n": 60, "cov": 1, "lam": "conf", "lam_c": 0.5, "beta": 1.0}

def _softnorm(sc):
    m = max(sc); e = [math.exp(x - m) for x in sc]; z = sum(e); return [x / z for x in e]

class V3:
    def __init__(self, lang, aac_lines, big_lines=None, g_ctx=3, a_params=None, G=None):
        """G = a prebuilt (e.g. loaded with SuffixIndex.load) index over the enlarged text; then big_lines is not needed (phone bundle)"""
        self.lang = lang; norm = lambda s: " ".join(P2.words_of(s, lang))
        aac = [n for n in map(norm, aac_lines) if n]; big = [n for n in map(norm, big_lines or []) if n] if G is None else []
        self.A = P2.LangModel(lang, aac, params=a_params)
        self.G = G if G is not None else suffix.SuffixIndex([s.split() for s in big], max_ctx=g_ctx + 1)
        self.fa = self.A.uni; self.fg = {w: self.G.uni.get(i, 0) for w, i in self.G.vocab.items() if w not in (BOS, EOS)}
        self.words = sorted(set(self.fa) | set(self.fg)); self._pool = {}; self.n_aac, self.n_big = len(aac), (len(big) if G is None else 0)

    # ------------------------------------------------------------------------------------------------------------- candidates
    def pool(self, prefix, rep, n):
        key = (prefix, rep, n); r = self._pool.get(key)
        if r is None:
            lo = bisect_left(self.words, prefix); hi = bisect_left(self.words, prefix + "￿"); ws = self.words[lo:hi]
            fa, fg = self.fa, self.fg
            r = ws if len(ws) <= n else heapq.nlargest(n, ws, key=lambda w: fa.get(w, 0) * rep + fg.get(w, 0))
            if len(self._pool) > 20000: self._pool.clear()
            self._pool[key] = r
        return r

    def conf(self, ctx):
        """AAC evidence c/(c+T) at the longest context suffix that has followers (same traversal order as predictor_v2._trie_dist)"""
        A = self.A; cap = A.params["ctx_cap"]; c = ctx[-cap:] if cap else ctx
        for st in range(len(c)):
            node = A.root
            for w in c[st:]:
                node = node.children.get(w)
                if node is None: break
            if node is not None and node.children:
                tot = sum(ch.count for ch in node.children.values()); return tot / (tot + len(node.children))
        if not ctx:
            tot = sum(A.start.values()); return tot / (tot + len(A.start)) if tot else 0.0
        return 0.0

    def rank(self, ctx, prefix="", p=None):
        return [(t[0], t[1]) for t in self._parts(ctx, prefix, p)]

    def rank_feats(self, ctx, prefix="", p=None):
        """Same candidates and order as rank(), with the components of the score (for learned re-rankers, aashay/bloom_improve/crossfit_*.py):
        [(score, word, word_prob_normalised, char12_softmax, P_A, P_G, count_A, count_G)], best first;  plus the AAC-evidence weight lambda of the query"""
        rows = self._parts(ctx, prefix, p); return [(t[0], t[1], t[2], t[3], t[4], t[5], self.fa.get(t[1], 0), self.fg.get(t[1], 0)) for t in rows], self._lam

    def _parts(self, ctx, prefix="", p=None):
        p = dict(DEFAULT, **(p or {})); A, G = self.A, self.G; cap = A.params["ctx_cap"]
        cand = list(self.pool(prefix, p["rep"], p["pool_n"])); seen = set(cand); dA = A._inf_dist(ctx[-cap:] if cap else ctx)
        extra = [w for w, _ in sorted(dA.items(), key=lambda x: -x[1])[:p["succ_n"]] if w.startswith(prefix)]
        hist = [BOS] + ctx
        for m, c, tot, T in G.chain(hist, p["g_cap"]):
            extra += [G.inv[i] for i, _ in c.most_common(p["succ_n"]) if G.inv[i].startswith(prefix) and G.inv[i] not in (BOS, EOS)]
        if p["cov"] and len(prefix) >= P2.COV_MINLEN:
            base = A.candidates(prefix); extra += base[len(A.pool(prefix)):]                    # predictor_v2's character-beam completions
        for w in extra:
            if w not in seen: seen.add(w); cand.append(w)
        self._lam = 0.0
        if not cand: return []
        pa = [dA.get(w, 0.0) for w in cand]; pg, _ = G.interp_probs(hist, cand, p["g_cap"], "abs", p["D"])
        lam = self.conf(ctx) if p["lam"] == "conf" else p["lam_c"]; self._lam = lam
        raw = [lam * x + (1 - lam) * y + 1e-12 for x, y in zip(pa, pg)]; z = sum(raw); inf = [x / z for x in raw]
        h = " ".join(ctx) + (" " if ctx else ""); chs = _softnorm([A.cm.logp_str(h, w + " ") for w in cand])
        sc = [p["w_inf"] * x + (1 - p["w_inf"]) * y for x, y in zip(inf, chs)]
        return sorted(zip(sc, cand, inf, chs, pa, pg), key=lambda x: (-x[0], x[1]))

    def predictor(self, p=None):
        """callable for the KSR harness: pred(ctx_words, typed_prefix, k) -> [word, ...]"""
        lang = self.lang
        def pred(ctx, prefix, k):
            c = [w for t in ctx for w in P2.words_of(t, lang)]; pre = "".join(P2.words_of(prefix or "", lang)) if prefix else ""
            return [w for _, w in self.rank(c, pre, p)[:k]]
        return pred
