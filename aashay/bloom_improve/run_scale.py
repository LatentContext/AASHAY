"""Scale gate: does a larger BLOOM (BLOOM-1b1, 1.07 B parameters) close the English gap to OPT-350m?  English, whole-message training text, selection on DEV only, the TEST messages are not touched.
  1. three seeds of the recipe that run_ladder.py chose for BLOOM-560m (results/bloom_sweep_en_dev.json, decisions.recipe) on BLOOM-1b1 -> dev per-character perplexity
  2. the three adapters averaged into one (rank 3r), dev perplexity
  3. keystroke savings on the development messages (same CPU stack and shortlist as round 4 of the ladder, so the numbers pair): BLOOM-1b1 best single and average, with the shipped, best and averaged BLOOM-560m
     adapters and the best OPT-350m adapter of the ladder as references
   python3 -I run_scale.py [--model bigscience/bloom-1b1] [--seeds 13 14 15] [--deadline-min 90]      ->  results/bloom_scale_en_dev.json, results/lm_ksr_scale_dev.json"""
import argparse, json, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); TRAIN = f"{AAS}/train"; RES = f"{AAS}/results"
PY = os.environ.get("AASHAY_PYTHON", sys.executable); CK = f"{TRAIN}/ckpt/scale"; JSON = f"{RES}/bloom_scale_en_dev.json"; LAD = f"{RES}/bloom_sweep_en_dev.json"; SHIPPED = f"{ROOT}/indic-generative-aac/backend/lm_adapters/en.pt"
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="bigscience/bloom-1b1"); ap.add_argument("--seeds", nargs="+", type=int, default=[13, 14, 15]); ap.add_argument("--deadline-min", type=float, default=90); A = ap.parse_args()
T0 = time.time(); os.makedirs(CK, exist_ok=True); TAG = A.model.split("/")[-1].replace("-", "")
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def load(): return json.load(open(JSON, encoding="utf-8")) if os.path.exists(JSON) else {"model": A.model, "runs": {}, "soup": None, "ksr_dev": None}
def save(d): json.dump(d, open(JSON + ".tmp", "w"), indent=1); os.replace(JSON + ".tmp", JSON)
lad = json.load(open(LAD, encoding="utf-8")); rec = lad["decisions"]["recipe"]["cfg"]; log("recipe of BLOOM-560m:", rec)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2")
def train(seed):
    name = f"{TAG}_s{seed}"; d = load()
    if d["runs"].get(name, {}).get("best_dev") is not None: return name
    if (time.time() - T0) / 60 > A.deadline_min: raise SystemExit("deadline reached")
    out = f"{CK}/{name}"; os.makedirs(out, exist_ok=True)
    cmd = [PY, "-I", "train_lm.py", "--out", out, "--langs", "en", "--aac-only", "--no-mt", "--aac-name", "aac_train_whole", "--model", A.model, "--rank", str(rec["rank"]), "--lr", str(rec["lr"]), "--tok-budget", str(rec["tok"]), "--ce-chunk", "256",
           "--epochs", str(rec["epochs"]), "--seed", str(seed), "--eval-steps", "60", "--lora-dropout", str(rec["drop"]), "--case", rec["case"]] + (["--bos", rec["bos"]] if rec["bos"] else [])
    log("RUN", name); t = time.time()
    for attempt in (1, 2):
        r = subprocess.run(cmd, cwd=TRAIN, env=env, capture_output=True, text=True); open(f"{TRAIN}/logs/scale_{name}.log", "w").write(r.stdout + r.stderr)
        if r.returncode == 0: break
        log(f"  attempt {attempt} failed rc {r.returncode}: {r.stderr[-300:]!r}"); time.sleep(20)
    m = re.search(r"best epoch (.+?) dev char-ppl ([0-9.]+) -> adapter_final.pt", r.stdout); st = re.search(r"\[start\].*?mean dev char-ppl ([0-9.]+)", r.stdout)
    if not (m and r.returncode == 0): raise RuntimeError(f"run {name} failed twice")
    for junk in ("last.pt", "best_dev.pt"):
        try: os.remove(f"{out}/{junk}")
        except OSError: pass
    d = load(); d["runs"][name] = {"seed": seed, "best_dev": float(m.group(2)), "best_at": m.group(1), "start_dev": float(st.group(1)) if st else None, "seconds": round(time.time() - t), "adapter": f"{out}/adapter_final.pt"}; save(d); log(f"  -> {name}: dev {m.group(2)} at {m.group(1)}"); return name
def soup(names, out):
    import torch
    ss = []
    for n in names:
        s = torch.load(load()["runs"][n]["adapter"], map_location="cpu"); ss.append(s["lora"] if isinstance(s, dict) and "lora" in s else s)
    res = {k: torch.cat([s[k].float() for s in ss], 1 if k.endswith(".A") else 0) / (len(ss) if k.endswith(".A") else 1) for k in ss[0]}
    os.makedirs(os.path.dirname(out), exist_ok=True); torch.save({k: v.half() for k, v in res.items()}, out)
names = [train(s) for s in A.seeds]; d = load(); devs = [d["runs"][n]["best_dev"] for n in names]
d["summary"] = {"dev": devs, "mean": statistics.mean(devs), "sd": statistics.stdev(devs) if len(devs) > 1 else None, "best_single": min(names, key=lambda n: d["runs"][n]["best_dev"])}
sp = f"{CK}/soup/adapter_final.pt"; soup(names, sp)
r = subprocess.run([PY, "-I", "train_lm.py", "--eval-only", "--model", A.model, "--adapter", sp, "--langs", "en", "--case", rec["case"]] + (["--bos", rec["bos"]] if rec["bos"] else []), cwd=TRAIN, env=env, capture_output=True, text=True)
line = [l for l in r.stdout.splitlines() if l.startswith("{")]; d["soup"] = {"adapter": sp, "dev": json.loads(line[-1])["dev_char_ppl_tok_loss"]["en"][0] if line else None}; save(d); log("SUMMARY", d["summary"], "SOUP", d["soup"])
# keystroke savings on dev: same shortlist (CPU stack v3 as in round 4 of the ladder) for every language model
def spec(name, model, adapter, case, bos=""): return f"{name}={model},lora={adapter},case={case}" + (f",bos={bos}" if bos else "")
b560 = "bigscience/bloom-560m"; best560 = lad["runs"][lad["decisions"]["recipe"]["run"]]["adapter"]; ob = lad["decisions"]["opt_best"]
lms = [spec("shipped", b560, SHIPPED, "lower"), spec("best560", b560, best560, rec["case"], rec["bos"]), spec("soup560", b560, lad["decisions"]["seeds"]["soup5_adapter"], rec["case"], rec["bos"]), spec("opt_best", "facebook/opt-350m", ob["adapter"], ob["cfg"]["case"], ob["cfg"]["bos"]),
       spec(f"{TAG}_best", A.model, d["runs"][d["summary"]["best_single"]]["adapter"], rec["case"], rec["bos"]), spec(f"{TAG}_soup", A.model, sp, rec["case"], rec["bos"])]
cmd = [PY, "-I", "../eval_lm_ksr.py", "--split", "dev", "--langs", "en", "--cpu", "v3", "--baseline", "v3:shipped", "--tag", "_scale", "--w-extra", "0.0", "0.03", "0.05", "0.2", "0.4", "--tau-extra", "0.7", "1.4", "--lms"] + lms
log("KSR dev:", " ".join(lms)); r = subprocess.run(cmd, cwd=TRAIN, env=dict(env, OMP_NUM_THREADS="4"), capture_output=True, text=True); open(f"{TRAIN}/logs/scale_ksr_dev.log", "w").write(r.stdout + r.stderr)
p = f"{RES}/lm_ksr_scale_dev.json"
if os.path.exists(p): d = load(); d["ksr_dev"] = json.load(open(p))["languages"]["en"]; save(d); log("KSR dev:", {k: (v["ksr5"], v.get("minus_baseline_ci95")) for k, v in d["ksr_dev"].items() if k.count(":") == 1})
else: log("KSR dev FAILED rc", r.returncode, r.stderr[-400:])
log("scale gate finished")
