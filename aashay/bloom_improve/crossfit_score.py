"""PLAN_V2 (GPU): language-model log-probabilities for the shortlist words of one split of crossfit_build.py.
Scores log P(candidate | start token + context) with the SAME definition as lm_rerank.py / eval_lm_ksr.py (lm_scoring/lmscore.scores_cached; context encoded once per context,
candidates run on its attention cache).  One score per (context, candidate word), shared by every typed-prefix query of that context.
   python3 -I crossfit_score.py LANG SPLIT --adapter ADAPTER.pt [--k 50 | --sel SEL.npy] [--only-hits] [--out lm_SPLIT.npy] [--model bigscience/bloom-560m] [--bos TOKEN] [--case lower|auto] [--mem-frac 0.3]
 --k K       score the best K words of every query (CPU order);  --sel: boolean mask over the rows of the npz instead (stage-A selection);  --only-hits: skip queries whose true word is not selected
 Output  <dir>/<out> float32 [rows] (NaN = not scored) and <out>.json (timing)."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("split"); ap.add_argument("--adapter", default=""); ap.add_argument("--k", type=int, default=50); ap.add_argument("--sel", default=""); ap.add_argument("--only-hits", action="store_true")
ap.add_argument("--out", default=""); ap.add_argument("--model", default="bigscience/bloom-560m"); ap.add_argument("--bos", default=None); ap.add_argument("--case", default="lower"); ap.add_argument("--mem-frac", type=float, default=0.0)
ap.add_argument("--chunk-pos", type=int, default=0, help="candidate token positions per output-layer chunk (default: the memory-safe 60 MB budget of lmscore; 360 is ~2x faster when the card is not shared)"); ap.add_argument("--weights", default=None, help="local directory with fine-tuned weights of --model (e.g. the baseline authors' OPT-350m fine-tune)"); ap.add_argument("--dir", default=""); ap.add_argument("--limit", type=int, default=0, help="smoke test: first N contexts"); a = ap.parse_args()
import torch
from lm_scoring import lmscore
from aashay_lm import v3
P2 = v3.P2; lang = a.lang; D = a.dir or f"{AAS}/train/ckpt/crossfit/{lang}"; OUT = f"{D}/{a.out or 'lm_' + a.split + '.npy'}"
dev = torch.device("cuda")
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
Z = np.load(f"{D}/{a.split}.npz"); X, cid, qoff, qmsg, qpos, qtrue = Z["X"], Z["cid"], Z["qoff"], Z["qmsg"], Z["qpos"], Z["qtrue"]
msgs = json.load(open(f"{D}/{a.split}_msgs.json", encoding="utf-8")); voc = json.load(open(f"{D}/vocab.json", encoding="utf-8")); inv = [None] * len(voc)
for w, i in voc.items(): inv[i] = w
nq = len(qtrue); rows = len(cid); pos_in_q = np.arange(rows) - np.repeat(qoff[:-1], np.diff(qoff))
sel = np.load(a.sel) if a.sel else (pos_in_q < a.k)
if a.only_hits:
    qid = np.repeat(np.arange(nq), np.diff(qoff)); hit = np.zeros(nq, bool); hit[qid[sel & (cid == qtrue[qid])]] = True; sel = sel & hit[qid]
    print(f"only-hits: {int(hit.sum())} of {nq} queries kept", flush=True)
qid = np.repeat(np.arange(nq), np.diff(qoff)); ctxkey = qmsg.astype(np.int64) * 4096 + qpos; rowctx = ctxkey[qid]
idx = np.nonzero(sel)[0]; order = idx[np.argsort(rowctx[idx], kind="stable")]; ck = rowctx[order]; cuts = np.nonzero(np.diff(ck))[0] + 1; groups = np.split(order, cuts)
print(f"{a.split}: {len(idx)} selected rows, {len(groups)} contexts", flush=True)
if a.limit: groups = groups[:a.limit]
gm, gtok, gbos, gpad = lmscore.load_generic(a.model, dev, a.weights, a.adapter or None, a.bos)
lm = np.full(rows, np.nan, dtype=np.float32); t0 = time.time(); npair = 0; start = 0; PART = OUT + ".partial.npz"; t_prev = 0.0
SIG = json.dumps([a.model, a.adapter, a.weights, a.case, a.bos, a.sel, a.k, a.only_hits, a.limit, len(groups), int(os.path.getmtime(a.sel)) if a.sel else 0], sort_keys=True)       # a partial file is resumed only for exactly this job
if os.path.exists(PART):
    try:
        z = np.load(PART, allow_pickle=False)
        if str(z["sig"]) == SIG: lm = z["lm"]; start = int(z["done"]); npair = int(z["npair"]); t_prev = float(z["elapsed"]); print(f"resuming from the partial file: {start}/{len(groups)} contexts already scored", flush=True)
    except Exception as e: print("partial file unusable, starting over:", repr(e)[:100], flush=True)
for gi, g in enumerate(groups):
    if gi < start: continue
    if gi > start and gi % 250 == 0: np.savez(PART, lm=lm, done=gi, npair=npair, elapsed=t_prev + time.time() - t0, sig=SIG)          # progress is saved every 250 contexts: a retry after a crash continues here
    key = int(rowctx[g[0]]); mi, pos = key // 4096, key % 4096
    ws = msgs[mi].split(" "); ctx = [w for x in ws[:pos] for w in P2.words_of(x, lang)]
    ids = np.unique(cid[g]); words = [inv[i] for i in ids]
    sc = lmscore.scores_cached(gm, gtok, gbos, gpad, dev, ctx, words, a.case, chunk=a.chunk_pos or None); npair += len(words)
    table = dict(zip(ids.tolist(), sc)); lm[g] = [table[i] for i in cid[g].tolist()]
    if gi % 500 == 0: print(f"   {gi}/{len(groups)} contexts, {time.time()-t0:.0f}s", flush=True)
dt = t_prev + time.time() - t0; np.save(OUT, lm)
if os.path.exists(PART): os.remove(PART)
json.dump({"lang": lang, "split": a.split, "adapter": a.adapter, "model": a.model, "bos": a.bos, "case": a.case, "k": a.k, "sel": a.sel, "only_hits": a.only_hits, "contexts": len(groups), "pairs": npair, "seconds": round(dt, 1), "ms_per_context": round(1000 * dt / max(1, len(groups)), 2)}, open(OUT + ".json", "w"), indent=1)
print(f"done: {len(groups)} contexts, {npair} (context, word) scores in {dt:.0f}s ({1000*dt/max(1,len(groups)):.1f} ms per context) -> {OUT}", flush=True)
