"""PLAN_V2 levers L2/L3 (CPU): learned re-ranker ("stacker") on top of the CPU shortlist and the language-model scores, one language.
Training data: the cross-fitted queries of the training messages (5 folds; CPU stack and BLOOM adapter of each fold have not seen the fold's messages).  Gates are judged on the DEV messages
(adapter and CPU stack trained on all training messages, as deployed) and, for the choice of settings, on the cross-validated training messages (stacker trained on four folds, replayed on the fifth),
which is ~8x more messages than dev, so settings are not tuned on dev.
Candidate sets: cpu50 = the 50 best words of the CPU stack (what lm_rerank.py scores today); a50 = the 50 best by stage A (crossfit_stageA.py, L3).
Systems: cpu5 (CPU stack only) | mix (fixed mixture 0.1 CPU + 0.9 LM, as deployed) | hgb (gradient boosting on CPU + LM features, pointwise) | + utility exponent gamma (score * remaining_units^gamma) chosen by cross-validation.
   OMP_NUM_THREADS=12 python3 -I crossfit_stack.py LANG [--sets cpu50,a50] [--iters 200] [--lm lm]      ->  results/crossfit_stack_<LANG>.json"""
import argparse, json, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import crossfit_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--sets", default="cpu50,a50"); ap.add_argument("--iters", type=int, default=200); ap.add_argument("--lm", default="lm", help="prefix of the score files lm_<tag>.npy")
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--dir", default=""); ap.add_argument("--gammas", default="0,0.25,0.5,1.0"); ap.add_argument("--no-cv", action="store_true"); ap.add_argument("--out-json", default=""); ap.add_argument("--leaf", type=int, default=31)
ap.add_argument("--kinds", default="hgb,mlp"); ap.add_argument("--no-sa", action="store_true", help="leave the stage-A score out of the ranker features (deployable without stage A)"); ap.add_argument("--froz", default="", help="prefix of a second language-model view (e.g. lm_froz): its features are added"); ap.add_argument("--tag", default=""); ap.add_argument("--mlp-epochs", type=int, default=25); ap.add_argument("--lr", type=float, default=0.08); ap.add_argument("--min-leaf", type=int, default=100); a = ap.parse_args()
lang = a.lang; D = a.dir or L.cf_dir(lang); t0 = time.time(); inv, ulen = L.vocab(lang, D); folds = [f"cf{f}" for f in range(a.folds)]; GAM = [float(g) for g in a.gammas.split(",")]
def log(*x): print(f"[{lang} stack {time.time()-t0:5.0f}s]", *x, flush=True)
S = {t: L.Split(lang, t, lm_name=f"{a.lm}_{t}.npy", D=D) for t in folds + ["dev"]}
for t in S:
    S[t].sa = np.load(f"{D}/sa_{t}.npy"); S[t].a50 = np.load(f"{D}/a50_{t}.npy")
    if a.froz: S[t].lmf = np.load(f"{D}/{a.froz}_{t}.npy")
log("loaded", {t: (s.nq, int(np.isfinite(s.lm).sum())) for t, s in S.items()})
def mask_of(s, name):
    ok = np.isfinite(s.lm); return ok & ((s.rank < 50) if name == "cpu50" else s.a50)
import copy
def design(s, name):
    m = mask_of(s, name)
    if a.froz: m = m & np.isfinite(s.lmf)
    sub = L.Sub(s, m); Fc, nc = L.cpu_features(s, sub, ulen); Fl, nl = L.lm_features(s, sub); mix = L.fixed_mix(s, sub)
    parts = [Fc, Fl, np.log(mix + 1e-9)[:, None]]; names = nc + nl + ["log_fixed_mix"]
    if not a.no_sa: parts.append(np.log(s.sa[sub.ri] + 1e-9)[:, None]); names.append("log_stageA")
    if a.froz:
        sf = copy.copy(s); sf.lm = s.lmf; Ff, nf = L.lm_features(sf, sub); parts += [Ff, (s.lm[sub.ri] - s.lmf[sub.ri])[:, None]]; names += ["froz_" + x for x in nf] + ["adapted_minus_frozen"]
    return sub, np.hstack(parts).astype(np.float32), names
DES = {(t, n): design(S[t], n) for t in S for n in a.sets.split(",")}; log("designs built")
def hit_queries(sub, s):
    pos = np.zeros(s.nq, bool); pos[s.qid[sub.ri][s.label[sub.ri]]] = True; return pos
class HGB:
    def __init__(self, designs):
        Xs, ys = [], []
        for sub, X, s in designs: keep = hit_queries(sub, s)[sub.seg_q]; Xs.append(X[keep]); ys.append(s.label[sub.ri][keep])
        self.m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=a.lr, max_leaf_nodes=a.leaf, min_samples_leaf=a.min_leaf, l2_regularization=1.0, early_stopping=False, random_state=0); self.m.fit(np.concatenate(Xs), np.concatenate(ys))
    def logp(self, sub, X): return np.log(self.m.predict_proba(X)[:, 1] + 1e-9)
class MLP:
    """listwise: softmax over the candidates of a query, cross-entropy on the true word (queries whose true word is among the candidates)"""
    def __init__(self, designs, seed=0):
        import torch; torch.manual_seed(seed); self.torch = torch; Xs = np.concatenate([X for _, X, _ in designs]); self.mu, self.sd = Xs.mean(0), Xs.std(0) + 1e-6; F = Xs.shape[1]; M = 0
        self.net = torch.nn.Sequential(torch.nn.Linear(F, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)); self.lin = torch.nn.Linear(F, 1)
        data = [self._pad(sub, X, s, True) for sub, X, s in designs]; M = max(d[0].shape[1] for d in data)
        Xp = torch.cat([torch.nn.functional.pad(d[0], (0, 0, 0, M - d[0].shape[1])) for d in data]); Mk = torch.cat([torch.nn.functional.pad(d[1], (0, M - d[1].shape[1])) for d in data]); Y = torch.cat([d[2] for d in data])
        opt = torch.optim.AdamW(list(self.net.parameters()) + list(self.lin.parameters()), lr=2e-3, weight_decay=1e-4); n = len(Y); g = torch.Generator().manual_seed(seed)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.mlp_epochs * ((n + 511) // 512))
        for ep in range(a.mlp_epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                b = perm[i:i + 512]; sc = self._score(Xp[b]).masked_fill(~Mk[b], -1e9); loss = torch.nn.functional.cross_entropy(sc, Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    def _score(self, Xp): return self.net(Xp).squeeze(-1) + self.lin(Xp).squeeze(-1)
    def _pad(self, sub, X, s, train):
        torch = self.torch; Xn = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32); lab = s.label[sub.ri]; cnt = sub.cnt; M = int(cnt.max()); Q = len(cnt); Xp = torch.zeros(Q, M, X.shape[1]); Mk = torch.zeros(Q, M, dtype=torch.bool)
        col = torch.tensor(np.arange(sub.n) - sub.starts[sub.seg]); row = torch.tensor(sub.seg); Xp[row, col] = Xn; Mk[row, col] = True
        y = torch.zeros(Q, dtype=torch.long); hitrow = np.nonzero(lab)[0]; y[torch.tensor(sub.seg[hitrow])] = col[torch.tensor(hitrow)]
        if train:
            has = torch.zeros(Q, dtype=torch.bool); has[torch.tensor(sub.seg[hitrow])] = True; return Xp[has], Mk[has], y[has]
        return Xp, Mk, y
    def logp(self, sub, X):
        torch = self.torch; Xp, Mk, _ = self._pad(sub, X, _Dummy(sub), False)
        with torch.no_grad(): sc = self._score(Xp).masked_fill(~Mk, -1e9); lp = torch.log_softmax(sc, -1)
        col = np.arange(sub.n) - sub.starts[sub.seg]; return lp[torch.tensor(sub.seg), torch.tensor(col)].numpy().astype(np.float64)
class _Dummy:
    def __init__(self, sub): self.label = np.zeros(sub.S.rows, bool)
def fit(kind, tags, name):
    designs = [(DES[(t, name)][0], DES[(t, name)][1], S[t]) for t in tags]; return HGB(designs) if kind == "hgb" else MLP(designs)
def ksr_items(s, sub, score): return L.replay_items(s, L.top_k_lists(s, sub, score))
R = {"lang": lang, "froz": a.froz, "lm": a.lm, "iters": a.iters, "leaf": a.leaf, "lr": a.lr, "dev": {}, "cv_train": {}, "n_messages": {t: len(S[t].msgs) for t in S}}
# ---- baselines
sub, _, _ = DES[("dev", "cpu50")]; items = {}
items["cpu5"] = L.replay_items(S["dev"], L.top_k_lists(S["dev"], L.Sub(S["dev"], S["dev"].rank < 5), S["dev"].X[S["dev"].rank < 5, 0]))
for n in a.sets.split(","):
    sub, X, names = DES[("dev", n)]; items[f"mix_{n}"] = ksr_items(S["dev"], sub, L.fixed_mix(S["dev"], sub))
R["dev"]["cpu5"] = L.ksr_of(items["cpu5"]); [R["dev"].__setitem__(f"mix_{n}", L.ksr_of(items[f"mix_{n}"])) for n in a.sets.split(",")]; log("dev baselines", {k: v for k, v in R["dev"].items()})
# ---- cross-validation on the training messages: settings (gamma, candidate set) chosen here, not on dev
KINDS = a.kinds.split(","); SETS = a.sets.split(",")
def with_gamma(sub, X, names, lp, g): return lp + g * np.log(np.maximum(X[:, names.index("remaining")], 0) + 1)
if not a.no_cv:
    for n in SETS:
        cv = {(k, g): [] for k in KINDS for g in GAM}; cvmix = []
        for f in folds:
            for k in KINDS:
                m = fit(k, [t for t in folds if t != f], n); sub, X, names = DES[(f, n)]; lp = m.logp(sub, X)
                for g in GAM: cv[(k, g)].append(ksr_items(S[f], sub, with_gamma(sub, X, names, lp, g)))
            cvmix.append(ksr_items(S[f], sub, L.fixed_mix(S[f], sub))); log(f"cv fold {f} {n} done")
        flat = lambda lst: [x for part in lst for x in part]
        R["cv_train"][n] = {"mix": L.ksr_of(flat(cvmix)), **{f"{k}_gamma{g}": L.ksr_of(flat(cv[(k, g)])) for k in KINDS for g in GAM}, "messages": sum(len(S[f].msgs) for f in folds)}; log("cv", n, R["cv_train"][n])
    best = max(((k, n, g) for k in KINDS for n in SETS for g in GAM), key=lambda x: R["cv_train"][x[1]][f"{x[0]}_gamma{x[2]}"]); R["chosen_on_cv"] = {"kind": best[0], "set": best[1], "gamma": best[2]}
else: best = (KINDS[0], SETS[0], 0.0); R["chosen_on_cv"] = {"kind": best[0], "set": best[1], "gamma": best[2], "note": "no cv"}
# ---- dev: trained on all folds
for n in SETS:
    for k in KINDS:
        m = fit(k, folds, n); sub, X, names = DES[("dev", n)]; lp = m.logp(sub, X)
        for g in GAM: it = ksr_items(S["dev"], sub, with_gamma(sub, X, names, lp, g)); items[f"{k}_{n}_g{g}"] = it; R["dev"][f"{k}_{n}_gamma{g}"] = L.ksr_of(it)
        log("dev", k, n, {kk: v for kk, v in R["dev"].items() if kk.startswith(f"{k}_{n}")})
k, n, g = best; key = f"{k}_{n}_g{g}"; ref = items["mix_cpu50"] if "mix_cpu50" in items else items[f"mix_{SETS[0]}"]
R["dev"]["chosen"] = {"system": key, "ksr": L.ksr_of(items[key]), "minus_fixed_mixture_cpu50": round(L.ksr_of(items[key]) - L.ksr_of(ref), 2), "ci95": L.boot_diff(items[key], ref)}
for kk in [kk for kk in items if kk[:3] in ("hgb", "mlp") and kk != key]: R["dev"].setdefault("vs_mix_ci95", {})[kk] = L.boot_diff(items[kk], ref, reps=2000)
json.dump(R, open(a.out_json or f"{L.AAS}/results/crossfit_stack_{lang}{a.tag}.json", "w"), indent=1); log("RESULT", json.dumps(R["dev"]["chosen"]), "cv chosen", R["chosen_on_cv"])
