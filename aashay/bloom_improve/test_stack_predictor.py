"""Checks of aashay_lm/stack_predictor.py against the stored training pipeline (bloom_improve/crossfit_lib.py), on the DEV messages only.
 1. features(): the 25 ranker features of 300 random stored queries equal crossfit_lib's (max abs difference);
 2. end to end: the CPU stack is rebuilt exactly as crossfit_build.py builds it, the language model is scored live, the exported ranker ranks -> the top-5 lists of the first N dev messages equal the lists obtained from the stored rows and scores;
 3. fallbacks: without a language model the CPU order is returned, with a broken ranker the fixed mixture.
   python3 -I test_stack_predictor.py LANG --ranker ranker.npz [--messages 8] [--device cuda|cpu] [--adapter ADAPTER.pt] [--dir CROSSFIT_DIR]"""
import argparse, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, HERE); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--ranker", required=True); ap.add_argument("--messages", type=int, default=8); ap.add_argument("--device", default="cuda"); ap.add_argument("--adapter", required=True)
ap.add_argument("--dir", default=""); ap.add_argument("--lm", default="lm_dev.npy"); ap.add_argument("--extra-aac", default=""); ap.add_argument("--extra-big", default=""); a = ap.parse_args()
import crossfit_lib as L
from aashay_lm import v3, text, stack_predictor as SP
P2 = v3.P2; lang = a.lang; D = a.dir or L.cf_dir(lang); S = L.Split(lang, "dev", lm_name=a.lm, D=D); inv, ulen = L.vocab(lang, D); rk = SP.NumpyRanker(a.ranker)
ok = (S.rank < 50) & np.isfinite(S.lm); sub = L.Sub(S, ok); Fc, _ = L.cpu_features(S, sub, ulen); Fl, _ = L.lm_features(S, sub); mix = L.fixed_mix(S, sub); F = np.hstack([Fc, Fl, np.log(mix + 1e-9)[:, None]]).astype(np.float32)
# ---- 1. features
rnd = random.Random(3); worst = 0.0; starts = sub.starts; qs = rnd.sample(range(len(starts)), min(300, len(starts)))
for qi in qs:
    lo, hi = starts[qi], starts[qi] + sub.cnt[qi]; rows_i = sub.ri[lo:hi]; q = int(sub.seg_q[lo]); mi, pos, typ = int(S.qmsg[q]), int(S.qpos[q]), int(S.qtyp[q]); ws = S.msgs[mi].split(" ")
    rows = [(S.X[r, 0], inv[S.cid[r]], S.X[r, 1], S.X[r, 2], S.X[r, 3], S.X[r, 4], S.X[r, 5], S.X[r, 6]) for r in rows_i]
    X, _ = SP.features(rows, S.qlam[q], typ, pos, set(ws[:pos]), S.lm[rows_i].astype(np.float64)); worst = max(worst, float(np.abs(X - F[lo:hi]).max()))
print(f"1. features: max |difference| over {len(qs)} queries = {worst:.2e}", "PASS" if worst < 1e-3 else "FAIL")
# ---- 2. end to end
def rd(n): return [x.strip() for x in open(f"{AAS}/data/corpora/{lang}/{n}.txt", encoding="utf-8") if x.strip()] if os.path.exists(f"{AAS}/data/corpora/{lang}/{n}.txt") else []
norm = lambda s: " ".join(P2.words_of(s, lang)); aac = rd("aac_train_whole") or rd("aac_train"); gen = rd("general"); random.Random(5).shuffle(gen); big = rd("conversational") + gen[:200000]; block = {norm(x) for n in ("dev", "test") for x in rd(n)}
fl = lambda L_: [x for x in L_ if norm(x) not in block]; xa = fl([x for n in a.extra_aac.split(",") if n for x in rd(n)]); xb = fl([x for n in a.extra_big.split(",") if n for x in rd(n)]); tr = fl(aac)
cpu = v3.V3(lang, tr + xa, fl(big + xb + tr + xa + rd("aac_mt")))
import torch
from lm_scoring import lmscore
dev = torch.device(a.device); gm, gtok, gbos, gpad = lmscore.load_generic("bigscience/bloom-560m", dev, None, a.adapter)
scorer = lambda ctx, words: lmscore.scores_cached(gm, gtok, gbos, gpad, dev, list(ctx), list(words), "lower")
sp = SP.StackPredictor(cpu, scorer, ranker=rk); agree = n = 0; t0 = time.time(); bad = []
for mi in range(a.messages):
    ws = S.msgs[mi].split(" ")
    for pos in range(len(ws)):
        wu = text.units(ws[pos])
        for typ in range(len(wu)):
            prefix = "".join(wu[:typ]); got = sp.predict(ws[:pos], prefix, 5)
            qid = np.nonzero((S.qmsg == mi) & (S.qpos == pos) & (S.qtyp == typ))[0]
            if len(qid) == 0: continue
            q = int(qid[0]); m = np.nonzero(sub.seg_q == q)[0]
            if len(m) == 0: continue
            lp = rk.logp(F[m]) + rk.gamma * np.log(np.maximum(F[m][:, SP.FEATURES.index("remaining")], 0) + 1); order = np.argsort(-lp, kind="stable"); want = [inv[S.cid[sub.ri[m[i]]]] for i in order[:5]]
            n += 1; agree += int(got == want)
            if got != want and len(bad) < 3: bad.append((ws[:pos], prefix, got, want))
print(f"2. end to end: top-5 lists equal to the stored pipeline in {agree}/{n} queries ({100*agree/max(n,1):.1f}%) of the first {a.messages} dev messages; per query ms: cpu {sp.stats['ms_cpu']/max(n,1):.1f}, lm {sp.stats['ms_lm']/max(n,1):.1f}, ranker {sp.stats['ms_ranker']/max(n,1):.2f}", "(device " + a.device + ")")
for b in bad: print("   differs:", b)
# ---- 3. fallbacks
ws = S.msgs[0].split(" "); cpu_only = SP.StackPredictor(cpu, None, ranker=rk).predict(ws[:1], "", 5); broken = SP.StackPredictor(cpu, scorer, ranker=None); mixed = broken.predict(ws[:1], "", 5); full = sp.predict(ws[:1], "", 5)
print("3. fallbacks: no language model ->", cpu_only, "| no ranker (fixed mixture) ->", mixed, "| full ->", full, "| counters", broken.stats["fallback_mixture"], sp.stats["fallback_cpu"])
