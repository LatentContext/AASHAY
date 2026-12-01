"""Shared code of the learned re-ranker (PLAN_V2 levers L1-L3): loading of the cross-fitted shortlists, features, replay of the keystroke-savings simulator on stored rankings, paired bootstrap.
All arrays are numpy; the rows of one query are consecutive (best CPU score first).  Nothing here touches the test messages unless a caller loads the 'test' split."""
import json, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
from aashay_lm import ksr, text
EPS = 1e-9

def cf_dir(lang): return f"{AAS}/train/ckpt/crossfit/{lang}"

class Split:
    """one split of crossfit_build.py (cf0..cf4, dev, test) with optional language-model scores (lm_<tag>.npy, NaN = not scored)"""
    def __init__(self, lang, tag, lm_name=None, D=None):
        D = D or cf_dir(lang); self.lang, self.tag, self.D = lang, tag, D; Z = np.load(f"{D}/{tag}.npz")
        for k in ("X", "cid", "qoff", "qmsg", "qpos", "qtyp", "qtrue", "qlam", "qlen"): setattr(self, k, Z[k])
        self.msgs = json.load(open(f"{D}/{tag}_msgs.json", encoding="utf-8")); self.nq = len(self.qtrue); self.rows = len(self.cid)
        self.counts = np.diff(self.qoff); self.qid = np.repeat(np.arange(self.nq), self.counts); self.rank = np.arange(self.rows) - self.qoff[:-1][self.qid]
        self.lm = np.load(f"{D}/{lm_name or 'lm_' + tag + '.npy'}") if (lm_name or os.path.exists(f"{D}/lm_{tag}.npy")) else None
        self.label = (self.cid == self.qtrue[self.qid])

_VOC = {}
def vocab(lang, D=None):
    """-> inv (id -> word), ulen (id -> typing units of the word)"""
    D = D or cf_dir(lang)
    if D not in _VOC:
        voc = json.load(open(f"{D}/vocab.json", encoding="utf-8")); inv = [None] * len(voc)
        for w, i in voc.items(): inv[i] = w
        p = f"{D}/ulen.npy"
        if os.path.exists(p) and len(np.load(p)) == len(inv): ulen = np.load(p)
        else: ulen = np.array([len(text.units(w)) for w in inv], dtype=np.int16); np.save(p, ulen)
        _VOC[D] = (inv, ulen)
    return _VOC[D]

def seg_reduce(fn, arr, seg_starts): return fn.reduceat(arr, seg_starts)

class Sub:
    """rows of a Split restricted to a boolean mask, regrouped by query: starts/counts/seg for segment operations"""
    def __init__(self, S, mask):
        self.S = S; self.ri = np.nonzero(mask)[0]; q = S.qid[self.ri]; self.seg_q = q                        # query id of each kept row
        brk = np.concatenate([[True], q[1:] != q[:-1]]) if len(q) else np.zeros(0, bool); self.starts = np.nonzero(brk)[0]; self.uq = q[self.starts]
        self.cnt = np.diff(np.append(self.starts, len(q))); self.seg = np.repeat(np.arange(len(self.starts)), self.cnt); self.n = len(self.ri)
    def segmax(self, v): return np.maximum.reduceat(v, self.starts)[self.seg]
    def segsum(self, v): return np.add.reduceat(v, self.starts)[self.seg]
    def segrank(self, score):
        """rank (0 = best) of every row inside its query by descending score"""
        order = np.lexsort((-score, self.seg)); r = np.empty(self.n, dtype=np.int32); r[order] = np.arange(self.n) - self.starts[self.seg[order]]; return r

def used_before(S):
    """row flag: the candidate word already occurred earlier in the same message (people repeat words: 'I want water, water please')"""
    V = int(max(S.cid.max(), S.qtrue.max())) + 2
    # first position of every (message, word id) from the true words of the queries (each word position has at least one query)
    key = S.qmsg.astype(np.int64) * V + S.qtrue; pos = S.qpos.astype(np.int64); order = np.lexsort((pos, key)); k, p = key[order], pos[order]
    keep = np.concatenate([[True], k[1:] != k[:-1]]); k, p = k[keep], p[keep]                                     # first position of each (message, word)
    rk = S.qmsg[S.qid].astype(np.int64) * V + S.cid; j = np.searchsorted(k, rk); j[j >= len(k)] = 0; hit = (k[j] == rk)
    return hit & (p[j] < S.qpos[S.qid])

def cpu_features(S, sub, ulen):
    """features of the CPU stack for the rows of sub (float32 [n, F]) and their names"""
    X = S.X[sub.ri]; ri = sub.ri; q = sub.seg_q; sc, inf, chs, pa, pg, fa, fg = (X[:, i] for i in range(7)); ul = ulen[S.cid[ri]].astype(np.float32)
    typ = S.qtyp[q].astype(np.float32); rem = ul - typ; rk = S.rank[ri].astype(np.float32); mx = sub.segmax(sc)
    cols = [np.log(sc + EPS), np.log(inf + EPS), np.log(chs + EPS), np.log(pa + EPS), np.log(pg + EPS), np.log1p(fa), np.log1p(fg), ul, rk, np.log(sc / (mx + EPS) + EPS), typ, S.qpos[q].astype(np.float32),
            S.qlam[q], rem, np.log1p(np.maximum(rem, 0)), used_before(S)[ri].astype(np.float32), (S.qpos[q] == 0).astype(np.float32)]
    names = ["log_score", "log_inf", "log_char12", "log_pA", "log_pG", "log_cntA", "log_cntG", "ulen", "cpu_rank", "log_rel_score", "typed", "pos", "lam", "remaining", "log_remaining", "used_before", "first_word"]
    return np.stack(cols, 1).astype(np.float32), names

def lm_features(S, sub):
    """language-model features of the scored rows of sub: log-prob, difference to the best, rank, softmax share, query entropy, margin"""
    lm = S.lm[sub.ri].astype(np.float64); mx = sub.segmax(lm); rel = lm - mx; e = np.exp(rel); z = sub.segsum(e); p = e / z; ent = sub.segsum(-p * np.log(p + EPS))
    r = sub.segrank(lm).astype(np.float32); top1 = np.maximum.reduceat(np.where(r == 0, p, 0.0), sub.starts)[sub.seg]
    sec = np.maximum.reduceat(np.where(r == 1, p, 0.0), sub.starts)[sub.seg]
    return np.stack([lm, rel, r, np.log(p + EPS), ent, top1 - sec, top1], 1).astype(np.float32), ["lm", "lm_rel", "lm_rank", "log_lm_softmax", "lm_entropy", "lm_margin", "lm_top1"]

def fixed_mix(S, sub, w=0.1, T=1.0):
    """the deployed mixture of lm_rerank.py on the rows of sub: w * score / sum(score) + (1 - w) * softmax(lm / T)"""
    sc = S.X[sub.ri, 0].astype(np.float64); zc = np.maximum(sub.segsum(sc), EPS); lm = S.lm[sub.ri].astype(np.float64) / T; e = np.exp(lm - sub.segmax(lm)); return w * sc / zc + (1 - w) * e / sub.segsum(e)

def top_k_lists(S, sub, score, k=5):
    """-> dict (message index, context tuple, typed prefix) -> list of the k best words, for every query of sub (queries outside sub have no entry = nothing to show).  Keyed per message so that
    systems that look at the message (oracle, repeated-word features) are replayed exactly."""
    inv, _ = vocab(S.lang, S.D); order = np.lexsort((-score, sub.seg)); out = {}; kth = np.arange(sub.n) - sub.starts[sub.seg[order]]; keep = order[kth < k]
    cid = S.cid[sub.ri]; res = {}
    for r in keep: res.setdefault(int(sub.seg_q[r]), []).append(inv[cid[r]])
    msgs = S.msgs; words_cache = {}
    for q, lst in res.items():
        mi = int(S.qmsg[q]); ws = words_cache.get(mi) or words_cache.setdefault(mi, msgs[mi].split(" ")); pos = int(S.qpos[q]); wu = text.units(ws[pos]); out[(mi, tuple(ws[:pos]), "".join(wu[:int(S.qtyp[q])]))] = lst
    return out

def replay_items(S, lists, k=5):
    """[(literal_actions, prediction_actions)] per message of the split, replaying the simulator on stored top-k lists"""
    res = []
    for mi, m in enumerate(S.msgs): res.append(ksr.replay(m, lambda ctx, prefix, kk, mi=mi: lists.get((mi, tuple(ctx), prefix), [])[:kk], k))
    return res

def ksr_of(items, idx=None):
    it = items if idx is None else [items[i] for i in idx]; lit = sum(i[0] for i in it); return round(100 * (lit - sum(i[1] for i in it)) / lit, 2)

def boot_diff(x, y, reps=5000, seed=11):
    """paired bootstrap over messages: KSR(x) - KSR(y), 95% interval"""
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps):
        ix = [rnd.randrange(n) for _ in range(n)]; lx = sum(x[i][0] for i in ix); ly = sum(y[i][0] for i in ix)
        d.append(100 * (lx - sum(x[i][1] for i in ix)) / lx - 100 * (ly - sum(y[i][1] for i in ix)) / ly)
    d.sort(); return [round(d[int(.025 * reps)], 2), round(d[int(.975 * reps) - 1], 2)]
