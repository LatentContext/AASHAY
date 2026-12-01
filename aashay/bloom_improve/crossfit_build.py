"""PLAN_V2 lever L1 (CPU): cross-fitted shortlists with CPU features for learning to re-rank, one language.
 * the training messages (aac_train_whole for English, aac_train otherwise) are cut into FOLDS folds (identical normalised messages stay together);
   for fold f the CPU stack v3 is built WITHOUT the messages of fold f (also removed from the enlarged text) and answers every (context, typed prefix) query of fold f
   -> the shortlist of the best TOPN words with the components of the score (honest: the stack has not seen the message);
 * the training text of each fold's BLOOM adapter is written to data/corpora/<lang>/aac_train_cf<f>.txt (the training messages without fold f);
 * "dev" (and, with --splits test, "test") use the stack built on all training messages, exactly as eval_lm_ksr.py builds it (dev and test messages blocked from the enlarged text).
 Output (untracked, train/ckpt/crossfit/<lang>/): folds.json, vocab.json, <split>.npz with
   X  float32 [rows, 7]  score, word probability, character-12-gram softmax, P_A, P_G, count_A, count_G   (rows of one query are consecutive, best first)
   cid int32 [rows] word id;  qoff int64 [queries+1];  qmsg, qpos, qtyp, qtrue (id of the true word), qlam, qlen (units of the true word); msgs (json): the messages of the split
   python3 -I crossfit_build.py LANG [--folds 5] [--topn 200] [--workers 12] [--splits cf,dev]"""
import argparse, json, multiprocessing as mp, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
from aashay_lm import v3, text
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--topn", type=int, default=200); ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--splits", default="cf,dev"); ap.add_argument("--seed", type=int, default=17); ap.add_argument("--general", type=int, default=200000); ap.add_argument("--limit", type=int, default=0, help="smoke test: messages per split")
ap.add_argument("--out", default=""); ap.add_argument("--extra-aac", default="", help="further text files added to the IN-DOMAIN part (the AAC training lines) of the CPU stack"); ap.add_argument("--extra-big", default="", help="names of further text files (data/corpora/<lang>/<name>.txt, comma separated, e.g. synthetic messages of a teacher model) added to the enlarged text of the CPU stack"); ap.add_argument("--kd-n", type=int, default=30000, help="splits=kd: number of conversational messages used as teacher-student contexts (typed prefix 0 and 1 only)"); ap.add_argument("--final", action="store_true", help="final-fit mode: training text = train + dev; blocks test only; splits must be 'test'"); a = ap.parse_args()
lang = a.lang; COR = f"{AAS}/data/corpora/{lang}"; OUT = a.out or f"{AAS}/train/ckpt/crossfit/{lang}"; os.makedirs(OUT, exist_ok=True)
def rd(n): p = f"{COR}/{n}.txt"; return [x.strip() for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []
norm = lambda s: " ".join(P2.words_of(s, lang))
t0 = time.time(); AAC_NAME = "aac_train_whole" if os.path.exists(f"{COR}/aac_train_whole.txt") else "aac_train"; aac = rd(AAC_NAME)
if a.final: aac = aac + rd("dev")
gen = rd("general"); random.Random(5).shuffle(gen); big_all = rd("conversational") + gen[:a.general]; mt = rd("aac_mt")
dev, test = rd("dev"), rd("test")
def build(train_lines, block_texts, fold=None):
    """CPU stack v3 on train_lines + the enlarged text, with every text in block_texts (normalised) removed from all of it"""
    block = {norm(x) for x in block_texts}; f = lambda L: [x for x in L if norm(x) not in block]
    fmt = lambda n: n.format(f=fold) if fold is not None else n
    tr = f(train_lines); xa = f([x for _n in a.extra_aac.split(",") if _n for x in rd(fmt(_n))]); xb = f([x for _n in a.extra_big.split(",") if _n for x in rd(fmt(_n))])
    return v3.V3(lang, tr + xa, f(big_all + xb + tr + xa + mt))
def log(*x): print(f"[{lang} {time.time()-t0:5.0f}s]", *x, flush=True)

VOC = json.load(open(f"{OUT}/vocab.json", encoding="utf-8")) if os.path.exists(f"{OUT}/vocab.json") else {}
def wid(w):
    i = VOC.get(w)
    if i is None: i = VOC[w] = len(VOC)
    return i
G = {}                                                    # worker globals (fork)
def work(task):
    lo, hi = task; mdl, msgs, qs = G["mdl"], G["msgs"], G["qs"]; rows, words, off, lam = [], [], [0], []
    for q in range(lo, hi):
        mi, pos, typ = qs[q]; ws = msgs[mi].split(" "); wu = text.units(ws[pos]); ctx = [w for x in ws[:pos] for w in P2.words_of(x, lang)]; pre = "".join(wu[:typ])
        pre = "".join(P2.words_of(pre, lang)) if pre else ""; r, l = mdl.rank_feats(ctx, pre); r = r[:a.topn]; lam.append(l)
        rows.extend((x[0], x[2], x[3], x[4], x[5], x[6], x[7]) for x in r); words.extend(x[1] for x in r); off.append(len(words))
    return lo, np.asarray(rows, dtype=np.float32).reshape(-1, 7), words, np.asarray(off[1:], dtype=np.int64), np.asarray(lam, dtype=np.float32)
def run_split(name, mdl, msgs, tag, maxtyp=None):
    """all (message, word position, typed units) queries of the messages -> one npz"""
    qs = [(mi, pos, typ) for mi, m in enumerate(msgs) for pos, w in enumerate(m.split(" ")) for typ in range(len(text.units(w))) if maxtyp is None or typ <= maxtyp]
    G["mdl"], G["msgs"], G["qs"] = mdl, msgs, qs; n = len(qs); step = max(1, n // (a.workers * 12)); tasks = [(i, min(n, i + step)) for i in range(0, n, step)]
    parts = {}; t1 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for lo, X, ws, off, lam in pool.imap_unordered(work, tasks): parts[lo] = (X, ws, off, lam)
    Xs, cid, qoff, lams, base = [], [], [0], [], 0
    for lo in sorted(parts):
        X, ws, off, lam = parts[lo]; Xs.append(X); cid.extend(wid(w) for w in ws); qoff.extend((off + base).tolist()); base += len(ws); lams.append(lam)
    qmsg = np.array([q[0] for q in qs], dtype=np.int32); qpos = np.array([q[1] for q in qs], dtype=np.int16); qtyp = np.array([q[2] for q in qs], dtype=np.int16)
    tw = [msgs[mi].split(" ")[pos] for mi, pos, _ in qs]; qtrue = np.array([wid(w) for w in tw], dtype=np.int32); qlen = np.array([len(text.units(w)) for w in tw], dtype=np.int16)
    np.savez(f"{OUT}/{tag}.npz", X=np.concatenate(Xs), cid=np.array(cid, dtype=np.int32), qoff=np.array(qoff, dtype=np.int64), qmsg=qmsg, qpos=qpos, qtyp=qtyp, qtrue=qtrue, qlam=np.concatenate(lams), qlen=qlen)
    json.dump(msgs, open(f"{OUT}/{tag}_msgs.json", "w", encoding="utf-8"), ensure_ascii=False)
    hit = sum(1 for q in range(n) if qtrue[q] in set(cid[qoff[q]:qoff[q + 1]]) ) if n < 400000 else -1
    log(f"{name}: {len(msgs)} messages, {n} queries, {len(cid)} rows, {time.time()-t1:.0f}s; true word in the {a.topn}-shortlist: {100*hit/n:.1f}% of queries")
    return n

splits = a.splits.split(",")
if "cf" in splits:
    keys = []; first = {}
    for x in aac:
        k = norm(x)
        if k and k not in first: first[k] = len(first); keys.append(k)
    order = list(range(len(keys))); random.Random(a.seed).shuffle(order); fold_of = {keys[j]: r % a.folds for r, j in enumerate(order)}
    json.dump({"aac": AAC_NAME, "seed": a.seed, "folds": a.folds, "n_unique_messages": len(keys), "fold_of": fold_of}, open(f"{OUT}/folds.json", "w", encoding="utf-8"), ensure_ascii=False)
    for f in range(a.folds):                              # all fold training texts first (the GPU queue starts adapters as soon as the files exist)
        open(f"{COR}/aac_train_cf{f}.txt", "w", encoding="utf-8").write("\n".join(x for x in aac if fold_of.get(norm(x)) != f) + "\n")
    for f in range(a.folds):
        held = [k for k in keys if fold_of[k] == f]; tr = [x for x in aac if fold_of.get(norm(x)) != f]
        if a.limit: held = held[:a.limit]
        mdl = build(tr, held + dev + test, fold=f); log(f"fold {f}: stack built on {len(tr)} training messages ({len(held)} held out)"); run_split(f"fold {f}", mdl, held, f"cf{f}"); del mdl
if "dev" in splits:
    mdl = build(aac, dev + test); m = dev[:a.limit or None]; bad = sum(1 for x in m if x != norm(x)); log(f"dev: stack on all {len(aac)} training messages; dev lines that differ from their normalised form: {bad}"); run_split("dev", mdl, m, "dev"); del mdl
if "kd" in splits:                                       # contexts for distillation: conversational messages (not dev/test), prefix 0 and 1, CPU stack on all training messages
    block = {norm(x) for x in dev + test}; conv = [norm(x) for x in rd("conversational")]; seen = set(); kd = []
    for x in conv:
        if x and x not in block and x not in seen and 3 <= len(x.split(" ")) <= 25: seen.add(x); kd.append(x)
    random.Random(a.seed).shuffle(kd); kd = kd[:a.kd_n]; mdl = build(aac, dev + test); log(f"kd: {len(kd)} conversational messages"); run_split("kd", mdl, kd, "kd", maxtyp=1); del mdl
if "test" in splits:
    mdl = build(aac, test if a.final else dev + test); m = test[:a.limit or None]; run_split("test", mdl, m, "test_final" if a.final else "test"); del mdl
json.dump(VOC, open(f"{OUT}/vocab.json", "w", encoding="utf-8"), ensure_ascii=False); log("done, vocabulary", len(VOC))
