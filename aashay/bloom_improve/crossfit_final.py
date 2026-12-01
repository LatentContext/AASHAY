"""PLAN_V2 final fit and TEST evaluation of the learned re-ranker, one language.  The test messages are used once per final system, here; every setting was fixed on dev / cross-validation before.
 phase select : stage A trained on the cross-fitted folds + dev, applied to test_final  -> sa_/sel_/a50_test_final.npy   (the rows the language model has to score)
 phase eval   : stacker (kind, candidate set, gamma chosen on cross-validation: results/crossfit_stack_<lang>.json) trained on the folds + dev, applied to test_final with the language-model scores
                lm_<view>_test_final.npy of each view (final adapters trained on train + dev; OPT views for the English control) -> keystroke savings on the test messages with paired intervals against every comparator.
   python3 -I crossfit_final.py LANG select
   python3 -I crossfit_final.py LANG eval --views lm=lm_test_final.npy [opt=lm_opt_test_final.npy ...] [--ref lm]
 Needs: crossfit_build.py LANG --splits test --final (shortlists of the test messages from the CPU stack trained on train + dev), the dev and fold files of the earlier phases."""
import argparse, json, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import crossfit_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("phase", choices=["select", "eval"]); ap.add_argument("--views", nargs="*", default=["lm=lm_test_final.npy"], help="name=score file of the test split (first = the system)")
ap.add_argument("--train-views", nargs="*", default=[], help="name=prefix of the training/dev score files of that view (default lm -> lm, opt -> lm_opt); the stacker of a view is trained on <prefix>_<tag>.npy")
ap.add_argument("--iters", type=int, default=200); ap.add_argument("--mlp-epochs", type=int, default=20); ap.add_argument("--frac", type=float, default=0.4); ap.add_argument("--tag", default="test_final"); ap.add_argument("--out", default="")
ap.add_argument("--test-dir", default="", help="directory of the evaluated split (default: the cross-fit directory); the stacker is always trained on the cross-fit directory"); ap.add_argument("--force-set", default="", help="candidate set (cpu50|a50) instead of the one chosen on cross-validation"); ap.add_argument("--force-kind", default="", help="hgb|mlp instead of the cross-validated choice"); ap.add_argument("--force-gamma", type=float, default=None); ap.add_argument("--select-no-dev", action="store_true", help="phase select: train stage A on the cross-fit folds only (a dev gate)"); ap.add_argument("--no-sa", action="store_true", help="the ranker does not use the stage-A score (deployable without stage A)"); ap.add_argument("--save-ranker", default="", help="save the ranker trained for the first view (numpy weights for the MLP) to this .npz so that aashay_lm/stack_predictor.py can run it without torch"); ap.add_argument("--ranker-dir", default="", help="<dir>/<lang>_<view>.npz: a ranker that exists there is LOADED (no training, so the evaluated ranker is exactly the saved/deployed file); one that does not exist is trained and saved there (CPU training is not bit-reproducible: +-0.1 keystroke savings between runs)"); ap.add_argument("--save-items", default="", help="write the per-message [literal, predicted] actions of every system to this json (for per-role tables and paired tests afterwards)"); ap.add_argument("--cpu50-only", action="store_true", help="phase select: no stage A, the language model scores the 50 best CPU words (sel = a50 = rank < 50, sa = 0)"); ap.add_argument("--proposed", default="", help="system whose paired differences to every other system are reported (default: <first view>_stacker)"); ap.add_argument("--external", nargs="*", default=[], help="name=path.json@key  per-message [literal, predicted] actions of a system evaluated elsewhere on the same test messages (eval_lm_ksr.py per-item files)"); ap.add_argument("--train-splits", default="cf0,cf1,cf2,cf3,cf4,dev", help="splits the stacker is trained on (a dev gate: cf0..cf4 only)"); a = ap.parse_args(); lang = a.lang; D = L.cf_dir(lang); inv, ulen = L.vocab(lang, D); folds = [f"cf{f}" for f in range(5)]; t0 = time.time()
def log(*x): print(f"[{lang} final {time.time()-t0:5.0f}s]", *x, flush=True)

if a.phase == "select" and a.cpu50_only:
    TD = a.test_dir or D; T = L.Split(lang, a.tag, D=TD); m50 = T.rank < 50; np.save(f"{TD}/sa_{a.tag}.npy", np.zeros(T.rows, dtype=np.float32)); np.save(f"{TD}/a50_{a.tag}.npy", m50); np.save(f"{TD}/sel_{a.tag}.npy", m50); log("cpu50 selection:", int(m50.sum()), "rows of", T.rows); sys.exit(0)
if a.phase == "select":
    rng = np.random.RandomState(3); trs = folds + ([] if a.select_no_dev else ["dev"]); S = {t: L.Split(lang, t, D=D) for t in trs}; X, y = [], []
    for t in trs:
        s = S[t]; haspos = np.zeros(s.nq, bool); haspos[s.qid[s.label]] = True; take = haspos & (rng.rand(s.nq) < a.frac); sub = L.Sub(s, take[s.qid]); F, _ = L.cpu_features(s, sub, L.vocab(lang, s.D)[1]); X.append(F); y.append(s.label[sub.ri])
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=0).fit(np.concatenate(X), np.concatenate(y)); log("stage A fitted on folds + dev")
    TD = a.test_dir or D; T = L.Split(lang, a.tag, D=TD); sub = L.Sub(T, np.ones(T.rows, bool)); F, _ = L.cpu_features(T, sub, L.vocab(lang, T.D)[1]); sa = m.predict_proba(F)[:, 1].astype(np.float32); np.save(f"{TD}/sa_{a.tag}.npy", sa)
    r = L.Sub(T, np.ones(T.rows, bool)).segrank(sa); a50 = r < 50; np.save(f"{TD}/a50_{a.tag}.npy", a50); np.save(f"{TD}/sel_{a.tag}.npy", a50 | (T.rank < 50)); log("test rows selected:", int((a50 | (T.rank < 50)).sum()), "of", T.rows); sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------- eval
cfg = json.load(open(f"{L.AAS}/results/crossfit_stack_{lang}.json")); ch = cfg["chosen_on_cv"]; kind, cset, gamma = a.force_kind or ch["kind"], a.force_set or ch["set"], (ch["gamma"] if a.force_gamma is None else a.force_gamma); log("settings (cross-validation unless forced):", kind, cset, gamma)
sys.argv = ["x", lang]; import importlib
TD = a.test_dir or D; T = L.Split(lang, a.tag, D=TD); T.sa = np.load(f"{TD}/sa_{a.tag}.npy"); T.a50 = np.load(f"{TD}/a50_{a.tag}.npy"); sel = np.load(f"{TD}/sel_{a.tag}.npy")
views = dict(v.split("=", 1) for v in a.views); trv = {"lm": "lm", "opt": "lm_opt"}; trv.update(dict(v.split("=", 1) for v in a.train_views))
def mask_of(s, name, lmcol): ok = np.isfinite(lmcol); return ok & ((s.rank < 50) if name == "cpu50" else s.a50)
def design(s, name, lmcol):
    m = mask_of(s, name, lmcol); sub = L.Sub(s, m); s2 = s; s2.lm = lmcol; Fc, nc = L.cpu_features(s2, sub, L.vocab(lang, s.D)[1]); Fl, nl = L.lm_features(s2, sub); mix = L.fixed_mix(s2, sub)
    parts = [Fc, Fl, np.log(mix + 1e-9)[:, None]]; names = nc + nl + ["log_fixed_mix"]
    if not a.no_sa: parts.append(np.log(s.sa[sub.ri] + 1e-9)[:, None]); names.append("log_stageA")
    return sub, np.hstack(parts).astype(np.float32), names
class MLP:
    def __init__(self, Xs, groups):
        import torch; torch.manual_seed(0); self.t = torch; X = np.concatenate(Xs); self.mu, self.sd = X.mean(0), X.std(0) + 1e-6; F = X.shape[1]
        self.net = torch.nn.Sequential(torch.nn.Linear(F, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)); self.lin = torch.nn.Linear(F, 1)
        data = [self.pad(sub, X_, s, True) for (sub, X_, s) in groups]; M = max(d[0].shape[1] for d in data)
        Xp = torch.cat([torch.nn.functional.pad(d[0], (0, 0, 0, M - d[0].shape[1])) for d in data]); Mk = torch.cat([torch.nn.functional.pad(d[1], (0, M - d[1].shape[1])) for d in data]); Y = torch.cat([d[2] for d in data])
        opt = torch.optim.AdamW(list(self.net.parameters()) + list(self.lin.parameters()), lr=2e-3, weight_decay=1e-4); n = len(Y); g = torch.Generator().manual_seed(0); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.mlp_epochs * ((n + 511) // 512))
        for ep in range(a.mlp_epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                b = perm[i:i + 512]; sc = self.score(Xp[b]).masked_fill(~Mk[b], -1e9); loss = torch.nn.functional.cross_entropy(sc, Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    def score(self, Xp): return self.net(Xp).squeeze(-1) + self.lin(Xp).squeeze(-1)
    def pad(self, sub, X, s, train):
        t = self.t; Xn = t.tensor((X - self.mu) / self.sd, dtype=t.float32); lab = s.label[sub.ri] if train else np.zeros(sub.n, bool); cnt = sub.cnt; M = int(cnt.max()); Q = len(cnt)
        Xp = t.zeros(Q, M, X.shape[1]); Mk = t.zeros(Q, M, dtype=t.bool); col = t.tensor(np.arange(sub.n) - sub.starts[sub.seg]); row = t.tensor(sub.seg); Xp[row, col] = Xn; Mk[row, col] = True
        y = t.zeros(Q, dtype=t.long); hit = np.nonzero(lab)[0]; y[t.tensor(sub.seg[hit])] = col[t.tensor(hit)]
        if train: has = t.zeros(Q, dtype=t.bool); has[t.tensor(sub.seg[hit])] = True; return Xp[has], Mk[has], y[has]
        return Xp, Mk, y
    def logp(self, sub, X):
        t = self.t; Xp, Mk, _ = self.pad(sub, X, None, False)
        with t.no_grad(): lp = t.log_softmax(self.score(Xp).masked_fill(~Mk, -1e9), -1)
        return lp[t.tensor(sub.seg), t.tensor(np.arange(sub.n) - sub.starts[sub.seg])].numpy().astype(np.float64)
class FrozenMLP:
    """a saved ranker (numpy export of an MLP trained earlier): nothing is trained, the evaluated ranker is the saved file"""
    def __init__(self, path, names):
        z = np.load(path, allow_pickle=False); assert [str(x) for x in z["names"]] == list(names), f"{path}: ranker columns differ from this design"
        self.mu, self.sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64); self.W = [z["net_0_weight"], z["net_2_weight"], z["net_4_weight"]]; self.b = [z["net_0_bias"], z["net_2_bias"], z["net_4_bias"]]; self.Wl, self.bl = z["lin_weight"], z["lin_bias"]
    def logp(self, sub, X):
        Z = (X.astype(np.float64) - self.mu) / self.sd; h = np.maximum(Z @ self.W[0].T + self.b[0], 0.0); h = np.maximum(h @ self.W[1].T + self.b[1], 0.0); s_ = (h @ self.W[2].T + self.b[2])[:, 0] + (Z @ self.Wl.T + self.bl)[:, 0]
        m = sub.segmax(s_); return s_ - m - np.log(sub.segsum(np.exp(s_ - m)))
class HGB:
    def __init__(self, Xs, groups):
        keep = [(sub, X, s) for (sub, X, s) in groups]; XX, yy = [], []
        for sub, X, s in keep: pos = np.zeros(s.nq, bool); pos[s.qid[sub.ri][s.label[sub.ri]]] = True; k = pos[sub.seg_q]; XX.append(X[k]); yy.append(s.label[sub.ri][k])
        self.m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=0).fit(np.concatenate(XX), np.concatenate(yy))
    def logp(self, sub, X): return np.log(self.m.predict_proba(X)[:, 1] + 1e-9)
res = {"lang": lang, "settings": ch, "test_messages": len(T.msgs), "systems": {}}; items = {}
base = L.Sub(T, T.rank < 5); items["cpu_top5_train_plus_dev"] = L.replay_items(T, L.top_k_lists(T, base, T.X[base.ri, 0]))
for vname, fname in views.items():
    lm_t = np.load(f"{TD}/{fname}"); pref = trv.get(vname, "lm"); groups = []; no_rank = pref == "none"
    rpath = f"{a.ranker_dir}/{lang}_{vname}.npz" if a.ranker_dir else ""; frozen = (not no_rank) and bool(rpath) and os.path.exists(rpath)
    for t in ([] if (no_rank or frozen) else a.train_splits.split(",")):
        s = L.Split(lang, t, lm_name=f"{pref}_{t}.npy", D=D); s.sa = np.load(f"{D}/sa_{t}.npy"); s.a50 = np.load(f"{D}/a50_{t}.npy"); sub, X, names = design(s, cset, s.lm); groups.append((sub, X, s))
    if not no_rank:
        subt, Xt, names = design(T, cset, lm_t); gam = gamma
        if frozen: model = FrozenMLP(rpath, names); gam = float(np.load(rpath)["gamma"]); log(f"view {vname}: ranker LOADED from {rpath} (gamma {gam})")
        else: model = HGB(None, groups) if kind == "hgb" else MLP([g[1] for g in groups], groups); log(f"view {vname}: stacker ({kind}) trained on {len(groups)} splits")
        lp = model.logp(subt, Xt) + gam * np.log(np.maximum(Xt[:, names.index("remaining")], 0) + 1)
        items[f"{vname}_stacker"] = L.replay_items(T, L.top_k_lists(T, subt, lp))
        outs = ([a.save_ranker] if (a.save_ranker and vname == list(views)[0]) else []) + ([rpath] if (rpath and not frozen) else [])
        for outp in outs:
            if kind != "mlp": log("save-ranker: only the MLP ranker can be exported without scikit-learn; skipped")
            else:
                sd = {k: v.detach().cpu().numpy() for k, v in {**{"net." + k: v for k, v in model.net.state_dict().items()}, **{"lin." + k: v for k, v in model.lin.state_dict().items()}}.items()}
                np.savez(outp, mu=model.mu, sd=model.sd, names=np.array(names), gamma=np.array(gamma), cset=np.array(cset), lang=np.array(lang), **{k.replace(".", "_"): v for k, v in sd.items()}); log("ranker saved to", outp)
    for nm, mk in (("cpu50", np.isfinite(lm_t) & (T.rank < 50)), ("union", np.isfinite(lm_t) & sel)):
        T.lm = lm_t; sb = L.Sub(T, mk); items[f"{vname}_fixed_mixture_{nm}"] = L.replay_items(T, L.top_k_lists(T, sb, L.fixed_mix(T, sb)))
        if nm == "cpu50": items[f"{vname}_lm_alone_cpu50"] = L.replay_items(T, L.top_k_lists(T, sb, L.fixed_mix(T, sb, w=0.0)))
for e in a.external:
    nm, rest = e.split("=", 1); path, key = rest.rsplit("@", 1); d = json.load(open(path)); items[nm] = [tuple(x) for x in d[key]]; assert len(items[nm]) == len(T.msgs), (nm, len(items[nm]), len(T.msgs))
    assert [x[0] for x in items[nm]] == [x[0] for x in items["cpu_top5_train_plus_dev"]], f"{nm}: characters per message differ from this test split (other message order or other messages)"
if a.save_items: json.dump({k: [list(x) for x in v] for k, v in items.items()}, open(a.save_items, "w")); log("per-message items saved to", a.save_items)
refname = f"{a.views[0].split('=')[0]}_fixed_mixture_cpu50"
for k, it in items.items(): res["systems"][k] = {"ksr": L.ksr_of(it), "minus_ref_ci95": (L.boot_diff(it, items[refname], reps=5000) if k != refname else None)}; print(f"{k:42s} {res['systems'][k]['ksr']:6.2f}  {res['systems'][k]['minus_ref_ci95']}")
prop = a.proposed or f"{a.views[0].split('=')[0]}_stacker"
for k, it in items.items():
    if k != prop: res["systems"][k]["proposed_minus_this"] = round(L.ksr_of(items[prop]) - L.ksr_of(it), 2); res["systems"][k]["proposed_minus_this_ci95"] = L.boot_diff(items[prop], it, reps=5000)
res["proposed"] = prop; res["reference"] = refname; json.dump(res, open(a.out or f"{L.AAS}/results/crossfit_final_{lang}.json", "w"), indent=1); log("saved")
