"""Runs the language-model scoring jobs of PLAN_V2 (crossfit_score.py) beside the training queue: a job starts when its inputs exist (adapter, stage-A selection), the GPU has enough free memory and fewer than --max-parallel
scoring jobs are running; it never starts a trainer.  Scoring jobs are latency-bound (the GPU is idle between small kernels), so two of them share the card with little loss.
   python3 -I crossfit_driver.py --langs en,hi,mr,gu [--max-parallel 2] [--need-gb 4.5] [--once-file STOP]"""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); TRAIN = f"{AAS}/train"; PY = os.environ.get("AASHAY_PYTHON", sys.executable)
ap = argparse.ArgumentParser(); ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--max-parallel", type=int, default=2); ap.add_argument("--need-gb", type=float, default=4.5); ap.add_argument("--stop-file", default=f"{TRAIN}/crossfit_driver.stop")
ap.add_argument("--tag", default="", help="suffix of the score files (lm<tag>_<split>.npy)"); ap.add_argument("--frozen", action="store_true", help="second view: the frozen BLOOM-560m (no adapter) with start token </s>, all splits"); ap.add_argument("--bos", default=""); ap.add_argument("--model", default=""); ap.add_argument("--case", default=""); ap.add_argument("--fold-prefix", default="", help="fold adapters are <TRAIN>/ckpt/cf_ad/<fold-prefix><lang>_f<k>; default <lang>_f<k>"); ap.add_argument("--full-dir", default="", help="dev adapters are <full-dir>/<lang>.pt"); ap.add_argument("--dev-adapter", default="", help="adapter of the dev split for all languages (e.g. the OPT adapter)"); ap.add_argument("--splits", default="dev,cf0,cf1,cf2,cf3,cf4"); a = ap.parse_args()
FULL = {"en": f"{TRAIN}/ckpt/bi2/r2_anchor_best_drop01/adapter_final.pt", "hi": f"{TRAIN}/ckpt/lm_adapters_ctrl/hi.pt", "mr": f"{TRAIN}/ckpt/lm_adapters_ctrl/mr.pt", "gu": f"{TRAIN}/ckpt/lm_adapters_ctrl/gu.pt"}
def adapter(lang, split):
    if a.frozen: return ""
    return (a.dev_adapter or (f"{a.full_dir}/{lang}.pt" if a.full_dir else FULL[lang])) if split == "dev" else f"{TRAIN}/ckpt/cf_ad/{a.fold_prefix}{lang}_f{split[2:]}/adapter_final.pt"
tasks = []
for lang in a.langs.split(","):
    for sp in a.splits.split(","):
        D = f"{TRAIN}/ckpt/crossfit/{lang}"; tasks.append({"lang": lang, "split": sp, "adapter": adapter(lang, sp), "sel": f"{D}/sel_{sp}.npy", "out": f"{D}/lm{a.tag}_{sp}.npy", "only_hits": sp != "dev"})
def ready(path):
    """train_lm.py writes adapter_final.pt and best_dev.pt as soon as training starts (the untrained state) and the queue job deletes best_dev.pt/last.pt when training is over:
    a fold adapter is finished only when adapter_final.pt exists and neither work file is left beside it"""
    d = os.path.dirname(path); return os.path.exists(path) and not os.path.exists(os.path.join(d, "best_dev.pt")) and not os.path.exists(os.path.join(d, "last.pt"))
def free_gb():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).strip().split(","); return (float(o[1]) - float(o[0])) / 1024
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
run = {}; failed = {}
while True:
    for k, (p, t) in list(run.items()):
        if p.poll() is not None:
            del run[k]
            if p.returncode != 0 or not os.path.exists(t["out"] + ".json"): failed[k] = failed.get(k, 0) + 1; log("FAILED", k, "rc", p.returncode, "attempt", failed[k])
            else: log("done", k)
    pend = [t for t in tasks if not os.path.exists(t["out"] + ".json") and (t["lang"], t["split"]) not in run and failed.get((t["lang"], t["split"]), 0) < 2]
    if not pend and not run: log("all scoring jobs finished"); break
    if os.path.exists(a.stop_file): log("stop file found; waiting for running jobs"); pend = []
    if not pend and not run: break
    for t in pend:
        if len(run) >= a.max_parallel: break
        if not ((a.frozen or ready(t["adapter"])) and os.path.exists(t["sel"])): continue
        if free_gb() < a.need_gb: break
        cmd = [PY, "-I", f"{HERE}/crossfit_score.py", t["lang"], t["split"], "--sel", t["sel"], "--out", os.path.basename(t["out"]), "--mem-frac", "0.32"] + (["--adapter", t["adapter"]] if t["adapter"] else []) + (["--bos", a.bos] if a.bos else []) + (["--model", a.model] if a.model else []) + (["--case", a.case] if a.case else []) + (["--only-hits"] if t["only_hits"] else [])
        lf = open(f"{TRAIN}/logs/crossfit_score_{t['lang']}_{t['split']}{a.tag}.log", "w"); env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2")
        p = subprocess.Popen(["taskset", "-c", "0-3", *cmd], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE, start_new_session=True); run[(t["lang"], t["split"])] = (p, t); log("start", t["lang"], t["split"]); time.sleep(25)
    time.sleep(15)
