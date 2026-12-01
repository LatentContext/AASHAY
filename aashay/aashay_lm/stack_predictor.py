"""Learned re-ranking predictor (PLAN_V2, opt-in; the current system stays the default).
Per keystroke:  CPU stack v3 -> the 50 best words with the components of their score  ->  BLOOM-560m (+ the language's adapter) scores the 50 words given the context  ->  small learned ranker
(a 2-layer network over the CPU components and the language-model scores, trained on cross-fitted data, exported as plain numpy arrays) -> the k best words.
Automatic fallbacks, so a missing piece never breaks typing:  ranker error -> the deployed fixed mixture 0.1 * CPU + 0.9 * softmax(LM);  language-model error or no GPU/model -> the CPU order.
The feature definitions are the ones of bloom_improve/crossfit_lib.py (cpu_features, lm_features, fixed_mix); bloom_improve/test_stack_predictor.py checks them against the stored training features.
   sp = StackPredictor(cpu_model, lm_scorer, ranker_path);  sp.predict(context_words, typed_prefix, k=5)   or   pred = sp.predictor()  (the KSR harness interface)"""
import math, time
import numpy as np
from . import text, v3
P2 = v3.P2
EPS = 1e-9
W_CPU = 0.1                                                                                        # the deployed mixture weight of lm_rerank.py

class NumpyRanker:
    """the exported ranker: score = MLP(z) + linear(z), z = (features - mu) / sd;  logp = log softmax of the scores over the candidates of one query"""
    def __init__(self, path):
        z = np.load(path, allow_pickle=False); self.mu, self.sd = z["mu"], z["sd"]; self.names = [str(x) for x in z["names"]]; self.gamma = float(z["gamma"]); self.cset = str(z["cset"]); self.lang = str(z["lang"])
        self.W = [z["net_0_weight"], z["net_2_weight"], z["net_4_weight"]]; self.b = [z["net_0_bias"], z["net_2_bias"], z["net_4_bias"]]; self.Wl, self.bl = z["lin_weight"], z["lin_bias"]
    def score(self, X):
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd; h = np.maximum(Z @ self.W[0].T + self.b[0], 0.0); h = np.maximum(h @ self.W[1].T + self.b[1], 0.0)
        return (h @ self.W[2].T + self.b[2])[:, 0] + (Z @ self.Wl.T + self.bl)[:, 0]
    def logp(self, X): s = self.score(X); m = s.max(); return s - (m + math.log(float(np.exp(s - m).sum())))

FEATURES = ["log_score", "log_inf", "log_char12", "log_pA", "log_pG", "log_cntA", "log_cntG", "ulen", "cpu_rank", "log_rel_score", "typed", "pos", "lam", "remaining", "log_remaining", "used_before", "first_word",
            "lm", "lm_rel", "lm_rank", "log_lm_softmax", "lm_entropy", "lm_margin", "lm_top1", "log_fixed_mix"]

def features(rows, lam, n_typed_units, pos, ctx_set, lm, ulen=None):
    """rows = [(score, word, word_prob, char12_softmax, P_A, P_G, count_A, count_G)] best first (the shortlist handed to the language model); lm = its log-probabilities  ->  X [n, 25] float32 in FEATURES order"""
    sc = np.array([r[0] for r in rows], dtype=np.float64); inf = np.array([r[2] for r in rows]); chs = np.array([r[3] for r in rows]); pa = np.array([r[4] for r in rows]); pg = np.array([r[5] for r in rows])
    fa = np.array([r[6] for r in rows], dtype=np.float64); fg = np.array([r[7] for r in rows], dtype=np.float64); words = [r[1] for r in rows]; n = len(rows)
    ul = np.array(ulen if ulen is not None else [len(text.units(w)) for w in words], dtype=np.float64); typ = float(n_typed_units); rem = ul - typ; rk = np.arange(n, dtype=np.float64); mx = sc.max()
    used = np.array([float(w in ctx_set) for w in words])
    cols = [np.log(sc + EPS), np.log(inf + EPS), np.log(chs + EPS), np.log(pa + EPS), np.log(pg + EPS), np.log1p(fa), np.log1p(fg), ul, rk, np.log(sc / (mx + EPS) + EPS), np.full(n, typ), np.full(n, float(pos)), np.full(n, float(lam)), rem,
            np.log1p(np.maximum(rem, 0)), used, np.full(n, float(pos == 0))]
    lm = np.asarray(lm, dtype=np.float64); rel = lm - lm.max(); e = np.exp(rel); z = e.sum(); p = e / z; ent = float((-p * np.log(p + EPS)).sum()); order = np.argsort(-lm, kind="stable"); r = np.empty(n); r[order] = np.arange(n)
    top1 = float(p[order[0]]); sec = float(p[order[1]]) if n > 1 else 0.0
    cols += [lm, rel, r, np.log(p + EPS), np.full(n, ent), np.full(n, top1 - sec), np.full(n, top1)]
    mix = W_CPU * sc / max(sc.sum(), EPS) + (1 - W_CPU) * p; cols.append(np.log(mix + 1e-9))
    return np.stack(cols, 1).astype(np.float32), mix

class StackPredictor:
    def __init__(self, cpu_model, lm_scorer=None, ranker_path=None, k_lm=50, ranker=None):
        """cpu_model: aashay_lm.v3.V3;  lm_scorer: callable (context_words, candidate_words) -> list of log-probabilities (e.g. lm_scoring.lmscore.scores_cached bound to a loaded model), or None;  ranker_path: .npz of NumpyRanker, or None"""
        self.cpu, self.lang, self.lm, self.k_lm = cpu_model, cpu_model.lang, lm_scorer, k_lm
        self.ranker = ranker or (NumpyRanker(ranker_path) if ranker_path else None)
        if self.ranker is not None:
            assert self.ranker.names == FEATURES, "the ranker was trained with other feature columns (e.g. the stage-A score): retrain it with --no-sa"
        self.stats = {"queries": 0, "fallback_cpu": 0, "fallback_mixture": 0, "ms_cpu": 0.0, "ms_lm": 0.0, "ms_ranker": 0.0}
    def rank(self, ctx, prefix):
        """-> ([(score, word)] best first, source).  source: "stack" (learned ranker), "mixture" (ranker error: the deployed fixed mixture 0.1 * CPU + 0.9 * softmax(LM)), "cpu" (no language model or it failed: CPU order).
        The k_lm shortlist words get probabilities that sum to 1 over the shortlist; the words below it follow in CPU order with their CPU scores, as in lm_rerank.rerank."""
        t0 = time.perf_counter(); lang = self.lang; c = [w for t in ctx for w in P2.words_of(t, lang)]; pre = "".join(P2.words_of(prefix, lang)) if prefix else ""
        allrows, lam = self.cpu.rank_feats(c, pre); rows = allrows[:self.k_lm]; self.stats["queries"] += 1; t1 = time.perf_counter(); self.stats["ms_cpu"] += 1000 * (t1 - t0)
        if not rows: return [], "cpu"
        words = [r[1] for r in rows]; tail = [(r[0], r[1]) for r in allrows[self.k_lm:]]; cpu_order = [(r[0], r[1]) for r in allrows]
        if self.lm is None: self.stats["fallback_cpu"] += 1; return cpu_order, "cpu"
        try:
            lm = self.lm(c, words)
            if lm is None or len(lm) != len(words): raise RuntimeError("no language-model scores")
        except Exception: self.stats["fallback_cpu"] += 1; return cpu_order, "cpu"
        t2 = time.perf_counter(); self.stats["ms_lm"] += 1000 * (t2 - t1); src = "stack"
        try:
            X, mix = features(rows, lam, len(text.units(prefix or "")), len(c), set(c), lm)
            if self.ranker is None: raise RuntimeError("no ranker")
            lp = self.ranker.logp(X) + self.ranker.gamma * np.log(np.maximum(X[:, FEATURES.index("remaining")], 0) + 1); p = np.exp(lp - lp.max()); p = p / p.sum()
        except Exception:
            self.stats["fallback_mixture"] += 1; src = "mixture"; _, p = features(rows, lam, len(text.units(prefix or "")), len(c), set(c), lm)
        self.stats["ms_ranker"] += 1000 * (time.perf_counter() - t2); order = np.argsort(-np.asarray(p), kind="stable"); self.last_source = src
        return [(float(p[i]), words[i]) for i in order] + tail, src
    def predict(self, ctx, prefix, k=5):
        ranked, _ = self.rank(ctx, prefix); return [w for _, w in ranked[:k]]
    def predictor(self): return lambda ctx, prefix, k: self.predict(ctx, prefix, k)
