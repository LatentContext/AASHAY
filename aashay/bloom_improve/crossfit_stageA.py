"""PLAN_V2 lever L3 (CPU): which 50 of the 200 CPU candidates should the language model score?  Stage A = gradient boosting on the CPU features only (no language model), trained to find the true word.
Cross-fitted: the model that picks candidates for fold f is trained on the other folds; for dev (and test) it is trained on all folds.
Writes into train/ckpt/crossfit/<lang>/:  sa_<tag>.npy (stage-A score per row),  sel_<tag>.npy (bool per row: CPU top-K union stage-A top-K, the rows the language model has to score)
and results/crossfit_stageA_<lang>.json (coverage of the true word and the keystroke-savings ceiling of a perfect ranker, for the CPU top-K, the stage-A top-K and their union).
   OMP_NUM_THREADS=12 python3 -I crossfit_stageA.py LANG [--k 50] [--frac 0.4] [--tags cf0,cf1,cf2,cf3,cf4,dev]"""
import argparse, json, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import crossfit_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--k", type=int, default=50); ap.add_argument("--frac", type=float, default=0.4); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--extra", default="dev", help="further splits scored by the model trained on all folds")
ap.add_argument("--dir", default=""); ap.add_argument("--iters", type=int, default=150); ap.add_argument("--out-json", default=""); a = ap.parse_args()
lang = a.lang; D = a.dir or L.cf_dir(lang); t0 = time.time(); rng = np.random.RandomState(3)
def log(*x): print(f"[{lang} stageA {time.time()-t0:5.0f}s]", *x, flush=True)
inv, ulen = L.vocab(lang, D); folds = [f"cf{f}" for f in range(a.folds)]; S = {t: L.Split(lang, t, D=D) for t in folds + a.extra.split(",")}; log("loaded", {t: s.nq for t, s in S.items()})
def feats(s, rows_mask=None):
    sub = L.Sub(s, np.ones(s.rows, bool) if rows_mask is None else rows_mask); F, names = L.cpu_features(s, sub, ulen); return sub, F
def training_set(tags):
    Xs, ys = [], []
    for t in tags:
        s = S[t]; haspos = np.zeros(s.nq, bool); haspos[s.qid[s.label]] = True; take = haspos & (rng.rand(s.nq) < a.frac); m = take[s.qid]; sub, F = feats(s, m); Xs.append(F); ys.append(s.label[sub.ri])
    return np.concatenate(Xs), np.concatenate(ys)
def fit(tags):
    X, y = training_set(tags); m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=0)
    t = time.time(); m.fit(X, y); log(f"fit on {len(y)} rows ({int(y.sum())} positives) in {time.time()-t:.0f}s"); return m
def score(m, s):
    sub, F = feats(s); sa = m.predict_proba(F)[:, 1].astype(np.float32); return sa
def topk_mask(s, v, k):
    """rows whose rank by v (descending) inside their query is < k"""
    sub = L.Sub(s, np.ones(s.rows, bool)); r = sub.segrank(v); return r < k
res = {"lang": lang, "k": a.k, "frac": a.frac, "iters": a.iters, "splits": {}}
for hold in folds + [None]:
    m = fit([t for t in folds if t != hold]); targets = [hold] if hold else a.extra.split(",")
    for t in targets:
        s = S[t]; sa = score(m, s); np.save(f"{D}/sa_{t}.npy", sa); cpu = s.rank < a.k; stg = topk_mask(s, sa, a.k); sel = cpu | stg; np.save(f"{D}/sel_{t}.npy", sel); np.save(f"{D}/a50_{t}.npy", stg)
        cov = lambda mask: round(100 * float(np.mean(np.bincount(s.qid[s.label & mask], minlength=s.nq) > 0)), 2)
        # keystroke-savings ceiling: a perfect ranker puts the true word first whenever it is in the set (replay on stored lists)
        def ceiling(mask):
            sub = L.Sub(s, mask); v = np.where(s.label[sub.ri], 2.0, 0.0) + np.log(s.X[sub.ri, 0] + 1e-9) * 1e-3; return L.ksr_of(L.replay_items(s, L.top_k_lists(s, sub, v)))
        res["splits"][t] = {"queries": s.nq, "rows_selected_union": int(sel.sum()), "avg_union_per_query": round(float(sel.sum()) / s.nq, 1), "coverage_cpu_topk": cov(cpu), "coverage_stageA_topk": cov(stg), "coverage_union": cov(sel), "coverage_cpu_top200": cov(np.ones(s.rows, bool))}
        if t == "dev" or t == "test": res["splits"][t].update({"ceiling_ksr_cpu_topk": ceiling(cpu), "ceiling_ksr_stageA_topk": ceiling(stg), "ceiling_ksr_union": ceiling(sel)})
        log(t, json.dumps(res["splits"][t]))
json.dump(res, open(a.out_json or f"{L.AAS}/results/crossfit_stageA_{lang}.json", "w"), indent=1); log("done")
