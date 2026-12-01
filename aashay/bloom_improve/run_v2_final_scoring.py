"""PLAN_V2, final TEST run, GPU part: language-model scores of the 50 best CPU words of every test message for every model view of every language (crossfit_score.py), resumable (a finished view is skipped).
The shortlists (test_final.npz: CPU stack trained on train + dev, test messages blocked; English: with the synthetic text) and the selections must exist (crossfit_build.py ... --splits test --final; crossfit_final.py LANG select --cpu50-only).
Views (every adapter is trained on the training messages only, the epoch/step chosen on dev, for BLOOM and OPT alike; the CPU stack and the ranker use train + dev):
  English   lm = BLOOM-560m plain adapter | s5 = BLOOM-560m student of the OPT-generated text | opt = OPT-350m adapter (our recipe) | optfrozen | optaac = the baseline authors' fine-tune
  hi mr gu  lm = BLOOM-560m final adapter | new = stage-1+2 adapter | shipped = the adapter of the app | optfrozen | optft = OPT-350m fine-tuned on the same text
   python3 -I run_v2_final_scoring.py [--langs en,hi,mr,gu] [--views lm,s6,...] [--device cuda] [--wait-gb 4.5]"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); TR = f"{AAS}/train/ckpt"; PY = os.environ.get("AASHAY_PYTHON", sys.executable)
OPT_AAC = f"{AAS}/baseline_paper_emlnlp_2025/extracted/opt-350m-aac_zip/opt-350m-aac"; SHIPPED = f"{ROOT}/indic-generative-aac/backend/lm_adapters"
ap = argparse.ArgumentParser(); ap.add_argument("--langs", default="en,hi,mr,gu"); ap.add_argument("--views", default=""); ap.add_argument("--wait-gb", type=float, default=4.5); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--mem-frac", default="0.40", help="share of the GPU memory one scoring process may use (3 processes at 0.30 fit the 12 GB card)"); ap.add_argument("--cores", default="0-3", help="CPU cores of the scoring process (taskset list)")
ap.add_argument("--chunk-pos", default="360"); ap.add_argument("--max-fail", type=int, default=3, help="a view that fails this many times is given up (an error is reported instead of retrying for ever)"); a = ap.parse_args()
sys.path.insert(0, HERE)
def dirs(lang): return f"{TR}/crossfit/en_final_synth" if lang == "en" else f"{TR}/crossfit/{lang}"
def spec(lang):
    """view -> extra arguments of crossfit_score.py"""
    B = ["--model", "bigscience/bloom-560m"]; O = ["--model", "facebook/opt-350m"]
    if lang == "en":
        return {"lm": B + ["--adapter", f"{TR}/bi2/r2_anchor_best_drop01/adapter_final.pt"], "s5": B + ["--adapter", f"{TR}/synth_en/s5_r32/adapter_final.pt"], "opt": O + ["--case", "auto", "--adapter", f"{TR}/bi2/o5_best_auto/adapter_final.pt"],
                "optfrozen": O + ["--case", "auto"], "optaac": O + ["--case", "auto", "--weights", OPT_AAC]}
    import opt_choice                                                                                  # 3-epoch or 6-epoch OPT fine-tune, whichever has the lower DEV perplexity (results/opt_indic_adapter_choice.json)
    return {"lm": B + ["--adapter", f"{TR}/final/{lang}_plain/adapter_final.pt"], "new": B + ["--adapter", f"{TR}/lm_adapters_v3/{lang}.pt"], "shipped": B + ["--adapter", f"{SHIPPED}/{lang}.pt"],
            "optfrozen": O, "optft": O + ["--adapter", opt_choice.adapter(lang)]}
def ready(args):
    for i, x in enumerate(args):
        if x == "--adapter":
            p = args[i + 1]; d = os.path.dirname(p)
            if not os.path.exists(p) or os.path.exists(os.path.join(d, "best_dev.pt")) or os.path.exists(os.path.join(d, "last.pt")): return False
    return True
def free_gb():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).strip().split(","); return (float(o[1]) - float(o[0])) / 1024
want = [v for v in a.views.split(",") if v]; DEFAULT = {"en": ["s5", "lm", "opt", "optfrozen", "optaac"], "hi": ["new", "optfrozen", "optft"], "mr": ["new", "optfrozen", "optft"], "gu": ["new", "optfrozen", "optft"]}; env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2"); todo = []
for lang in a.langs.split(","):
    for view, args in spec(lang).items():
        if (want or DEFAULT[lang]) and view not in (want or DEFAULT[lang]): continue
        D = dirs(lang); out = f"lm_{view}_test_final.npy"
        if not os.path.exists(f"{D}/test_final.npz") or not os.path.exists(f"{D}/sel_test_final.npy"): print("missing shortlist or selection for", lang); continue
        if os.path.exists(f"{D}/{out}.json"): continue
        todo.append((lang, view, ["taskset", "-c", a.cores, PY, "-I", f"{HERE}/crossfit_score.py", lang, "test_final", "--dir", D, "--sel", f"{D}/sel_test_final.npy", "--out", out, "--mem-frac", a.mem_frac, "--chunk-pos", a.chunk_pos] + (["--case", "lower"] if "--case" not in args else []) + args, args))
print(len(todo), "scoring jobs:", [(l, v) for l, v, _, _ in todo])
if a.dry_run: sys.exit(0)
pending = list(todo); fails = {}
while pending:
    progressed = False
    for job in list(pending):
        lang, view, cmd, args = job
        if not ready(args): continue
        while free_gb() < a.wait_gb: time.sleep(20)
        t = time.time(); log = open(f"{AAS}/train/logs/final_score_{lang}_{view}.log", "w"); r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        print(time.strftime("%H:%M:%S"), lang, view, "rc", r.returncode, f"{(time.time()-t)/60:.1f} min", flush=True)
        if r.returncode == 0: pending.remove(job); progressed = True
        else:
            fails[(lang, view)] = fails.get((lang, view), 0) + 1; time.sleep(30)
            if fails[(lang, view)] >= a.max_fail: print("GIVING UP", lang, view, "after", fails[(lang, view)], "failures: see", f"train/logs/final_score_{lang}_{view}.log", flush=True); pending.remove(job)
    if pending and not progressed: time.sleep(60)
print("all final scoring jobs finished" if not fails else f"finished, failed views: {sorted(k for k, v in fails.items() if v >= a.max_fail)}")
