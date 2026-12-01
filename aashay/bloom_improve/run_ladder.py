"""BLOOM-560m improvement ladder, English.  Selection uses DEV only; the TEST messages are not touched here (they are used once at the end, for the final choice).
Every step is a named run whose result goes to results/bloom_sweep_en_dev.json; finished runs are skipped, so a retry of the queue job resumes where it stopped.
  Round 0  anchor      the recipe of the shipped adapter (rank 16, lr 2e-4, about 16 sentences per batch) on the new trainer; two more seeds measure the noise of the dev metric
  Round 1  format      start token </s> (BLOOM was trained with </s> between documents and never saw <s>) and the baseline's automatic casing, 2 x 2 around the anchor
  Round 2  recipe      rank {8,16,32} x lr {1e-4,2e-4} under the chosen format, then batch size, LoRA dropout and training length (1 / 2 epochs) at the best cell, and their combination
  Round 3  robustness  five seeds of the best recipe: mean and spread of the dev metric, and the seed soup (the five weight changes averaged = one adapter of rank 5r)
  Round 5  OPT-350m    the same trainer and the same effort: rank {16,64} x lr {1e-4,2e-4}, and the best BLOOM recipe (the equal-effort control)
  Round 4  keystroke savings on DEV (KSR@5, v3 shortlist of 50) of the shipped adapter, the anchor, the best single run, the soup and the best OPT adapter
  python3 -I run_ladder.py [--steps r0 r1 r2 r3 r5 r4] [--deadline-min 180]
Training text: aac_train_whole (the 2,638 whole English messages of the original train split, what the shipped adapter was trained on).  The first attempt of this ladder used aac_train.txt, which splits English messages into sentences while
dev, test and the shipped adapter use whole messages; it was stopped after its first run (anchor 2.3827 on the split text, results/bloom_sweep_en_dev_split_sentences.json) and restarted on the matched text.
Selection rule, fixed before any run: lowest dev per-character perplexity; a format change is adopted only if it beats the anchor by more than max(0.01, 2 x the spread of the anchor over three seeds)."""
import argparse, json, math, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); TRAIN = f"{AAS}/train"; RES = f"{AAS}/results"
PY = os.environ.get("AASHAY_PYTHON", sys.executable); CK = f"{TRAIN}/ckpt/bi2"; JSON = f"{RES}/bloom_sweep_en_dev.json"; SHIPPED = f"{ROOT}/indic-generative-aac/backend/lm_adapters/en.pt"
ap = argparse.ArgumentParser(); ap.add_argument("--steps", nargs="+", default=["r0", "r1", "r2", "r3", "r5", "r4"]); ap.add_argument("--deadline-min", type=float, default=180); ap.add_argument("--dry-run", action="store_true"); A = ap.parse_args()
T0 = time.time(); os.makedirs(CK, exist_ok=True); os.makedirs(f"{TRAIN}/logs", exist_ok=True)
BLOOM = dict(model="bigscience/bloom-560m", rank=16, lr=2e-4, tok=250, drop=0.0, wd=0.0, bos="", case="lower", epochs=3, seed=13, eval_steps=60, aac="aac_train_whole")        # whole English messages, as evaluated (aac_train.txt splits them into sentences)
OPT = dict(BLOOM, model="facebook/opt-350m")
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def load(): return json.load(open(JSON, encoding="utf-8")) if os.path.exists(JSON) else {"runs": {}, "decisions": {}, "ksr_dev": None}
def save(d): json.dump(d, open(JSON + ".tmp", "w"), indent=1); os.replace(JSON + ".tmp", JSON)
def over(): return (time.time() - T0) / 60 > A.deadline_min
def train(name, base, **kw):
    """one adapter on the English AAC train text; result = best dev per-character perplexity (checked every eval_steps steps)"""
    cfg = dict(base, **kw); d = load()
    if d["runs"].get(name, {}).get("best_dev") is not None: return d["runs"][name]
    if over(): raise SystemExit(f"deadline reached before {name}")
    out = f"{CK}/{name}"; os.makedirs(out, exist_ok=True); lg = f"{TRAIN}/logs/bi_{name}.log"
    cmd = [PY, "-I", "train_lm.py", "--out", out, "--langs", "en", "--aac-only", "--no-mt", "--model", cfg["model"], "--rank", str(cfg["rank"]), "--lr", str(cfg["lr"]), "--tok-budget", str(cfg["tok"]), "--ce-chunk", "256",
           "--epochs", str(cfg["epochs"]), "--seed", str(cfg["seed"]), "--aac-name", cfg["aac"], "--eval-steps", str(cfg["eval_steps"]), "--lora-dropout", str(cfg["drop"]), "--weight-decay", str(cfg["wd"]), "--case", cfg["case"]] + (["--bos", cfg["bos"]] if cfg["bos"] else [])
    log("RUN", name, {k: v for k, v in cfg.items() if BLOOM.get(k) != v or k == "model"})
    if A.dry_run: return {}
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2"); t = time.time()
    for attempt in (1, 2):
        r = subprocess.run(cmd, cwd=TRAIN, env=env, capture_output=True, text=True); open(lg, "w").write(r.stdout + r.stderr)
        if r.returncode == 0: break
        log(f"  {name}: attempt {attempt} failed (rc {r.returncode}): {r.stderr[-300:]!r}"); time.sleep(20)
    m = re.search(r"best epoch (.+?) dev char-ppl ([0-9.]+) -> adapter_final.pt", r.stdout); st = re.search(r"\[start\].*?mean dev char-ppl ([0-9.]+)", r.stdout)
    curve = [(int(a), float(b)) for a, b in re.findall(r"\[step (\d+)\].*?mean dev char-ppl ([0-9.]+)", r.stdout)]
    if not (m and r.returncode == 0): raise RuntimeError(f"run {name} failed twice, see {lg}")
    res = {"cfg": cfg, "best_dev": float(m.group(2)), "best_at": m.group(1) if m else None, "start_dev": float(st.group(1)) if st else None, "curve": curve, "seconds": round(time.time() - t), "returncode": r.returncode,
           "adapter": f"{out}/adapter_final.pt"}
    for junk in ("last.pt", "best_dev.pt"):
        try: os.remove(f"{out}/{junk}")
        except OSError: pass
    d = load(); d["runs"][name] = res; save(d); log(f"  -> {name}: best dev {res['best_dev']} at {res['best_at']} (start {res['start_dev']}), {res['seconds']}s, rc {r.returncode}"); return res
def dev(d, name): return d["runs"][name]["best_dev"]
def soup(names, out):
    import torch
    ss = []
    for n in names:
        s = torch.load(load()["runs"][n]["adapter"], map_location="cpu"); ss.append(s["lora"] if isinstance(s, dict) and "lora" in s else s)
    res = {}
    for k in ss[0]: res[k] = torch.cat([s[k].float() for s in ss], 1 if k.endswith(".A") else 0) / (len(ss) if k.endswith(".A") else 1)      # (sum_i A_i B_i) / n  =  [A_1 .. A_n]/n @ [B_1; ..; B_n]
    os.makedirs(os.path.dirname(out), exist_ok=True); torch.save({k: v.half() for k, v in res.items()}, out)
def dev_of_adapter(adapter, cfg):
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2")
    r = subprocess.run([PY, "-I", "train_lm.py", "--eval-only", "--model", cfg["model"], "--adapter", adapter, "--langs", "en", "--case", cfg["case"]] + (["--bos", cfg["bos"]] if cfg["bos"] else []), cwd=TRAIN, env=env, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]; return json.loads(line[-1])["dev_char_ppl_tok_loss"]["en"][0] if line else None

# --------------------------------------------------------------------------------------------------------------------------------------------------------------- rounds
def r0():
    for s in (13, 14, 15): train(f"r0_anchor_s{s}", BLOOM, seed=s)
def r1():
    d = load(); train("r1_eos", BLOOM, bos="</s>"); train("r1_auto", BLOOM, case="auto"); train("r1_eos_auto", BLOOM, bos="</s>", case="auto"); d = load()
    sp = statistics.pstdev([dev(d, f"r0_anchor_s{s}") for s in (13, 14, 15)]); thr = max(0.01, 2 * sp); a = dev(d, "r0_anchor_s13")
    cand = {"anchor": (a, {}), "eos": (dev(d, "r1_eos"), {"bos": "</s>"}), "auto": (dev(d, "r1_auto"), {"case": "auto"}), "eos_auto": (dev(d, "r1_eos_auto"), {"bos": "</s>", "case": "auto"})}
    best = min(cand, key=lambda k: cand[k][0]); pick = best if a - cand[best][0] > thr else "anchor"
    d["decisions"]["format"] = {"seed_sd": sp, "threshold": thr, "dev": {k: v[0] for k, v in cand.items()}, "chosen": pick, "args": cand[pick][1]}; save(d); log("FORMAT decision:", d["decisions"]["format"])
def fmt_args(d): return d["decisions"]["format"]["args"]
def fmt_name(d): return d["decisions"]["format"]["chosen"]
def cell(d, r, lr):
    if (r, lr) == (16, 2e-4): return {"anchor": "r0_anchor_s13", "eos": "r1_eos", "auto": "r1_auto", "eos_auto": "r1_eos_auto"}[fmt_name(d)]      # that cell is the run of round 0 / 1 with the chosen format
    return f"r2_{fmt_name(d)}_r{r}_lr{lr:g}"
def r2():
    d = load(); F = fmt_args(d); fn = fmt_name(d)
    for r in (8, 16, 32):
        for lr in (1e-4, 2e-4):
            train(cell(d, r, lr), BLOOM, rank=r, lr=lr, **F)
    d = load(); cells = [(dev(d, cell(d, r, lr)), r, lr) for r in (8, 16, 32) for lr in (1e-4, 2e-4)]; _, br, blr = min(cells)
    V = {"tok700": {"tok": 700}, "drop01": {"drop": 0.1}, "ep1": {"epochs": 1}, "ep2": {"epochs": 2}}                                  # one-factor variants at the best cell
    for k, v in V.items(): train(f"r2_{fn}_best_{k}", BLOOM, rank=br, lr=blr, **F, **v)
    d = load(); base_n = cell(d, br, blr); thr = d["decisions"]["format"]["threshold"]; dv = {k: dev(d, f"r2_{fn}_best_{k}") for k in V}; b0 = dev(d, base_n); adopt = {}
    for k in ("tok700", "drop01"):
        if b0 - dv[k] > thr: adopt.update(V[k])
    eps = [k for k in ("ep1", "ep2") if b0 - dv[k] > thr]
    if eps: adopt.update(V[min(eps, key=dv.get)])
    opts = {"cell": (b0, {})}; opts.update({k: (dv[k], V[k]) for k in V}); name = {"cell": base_n, **{k: f"r2_{fn}_best_{k}" for k in V}}
    if len(adopt) >= 2: train(f"r2_{fn}_best_combo", BLOOM, rank=br, lr=blr, **F, **adopt); d = load(); opts["combo"] = (dev(d, f"r2_{fn}_best_combo"), adopt); name["combo"] = f"r2_{fn}_best_combo"
    bk = min(opts, key=lambda k: opts[k][0]); cfg = dict(BLOOM, rank=br, lr=blr, **F); cfg.update(opts[bk][1])
    d["decisions"]["recipe"] = {"grid_dev": {f"r{r}_lr{lr:g}": dev(d, cell(d, r, lr)) for r in (8, 16, 32) for lr in (1e-4, 2e-4)}, "best_cell": [br, blr], "options_dev": {k: v[0] for k, v in opts.items()}, "chosen": bk, "run": name[bk],
                                "cfg": {k: cfg[k] for k in ("rank", "lr", "tok", "drop", "bos", "case", "epochs")}}; save(d); log("RECIPE decision:", d["decisions"]["recipe"])
def best_cfg(d, model=BLOOM): c = d["decisions"]["recipe"]["cfg"]; return dict(model, **c)
def r3():
    d = load(); cfg = best_cfg(d); run0 = d["decisions"]["recipe"]["run"]; names = [run0]
    for s in (14, 15, 16, 17): train(f"r3_best_s{s}", BLOOM, **dict(cfg, seed=s)); names.append(f"r3_best_s{s}")
    d = load(); runs = [dev(d, n) for n in names if d["runs"][n]["best_dev"] is not None]; sp = f"{CK}/soup5/adapter_final.pt"
    if len(runs) == 5:
        soup(names, sp); sd = dev_of_adapter(sp, cfg); d = load()
        d["decisions"]["seeds"] = {"runs": names, "dev": runs, "mean": statistics.mean(runs), "sd": statistics.stdev(runs), "soup5_dev": sd, "soup5_adapter": sp}; save(d); log("SEEDS / SOUP:", d["decisions"]["seeds"])
def r5():
    d = load()
    for r in (16, 64):
        for lr in (1e-4, 2e-4): train(f"o5_r{r}_lr{lr:g}", OPT, rank=r, lr=lr)
    d = load(); cells = [(dev(d, f"o5_r{r}_lr{lr:g}"), r, lr) for r in (16, 64) for lr in (1e-4, 2e-4)]; _, orr, olr = min(cells)
    cfgB = best_cfg(d); train("o5_bloom_recipe", OPT, rank=cfgB["rank"], lr=cfgB["lr"], tok=cfgB["tok"], drop=cfgB["drop"], epochs=cfgB["epochs"]); train("o5_best_auto", OPT, rank=orr, lr=olr, case="auto"); train("o5_best_ep1", OPT, rank=orr, lr=olr, epochs=1); d = load()
    pool = {f"o5_r{r}_lr{lr:g}": c for (c, r, lr) in cells}; pool["o5_bloom_recipe"] = dev(d, "o5_bloom_recipe"); pool["o5_best_auto"] = dev(d, "o5_best_auto"); pool["o5_best_ep1"] = dev(d, "o5_best_ep1"); bn = min(pool, key=pool.get)
    d["decisions"]["opt_best"] = {"run": bn, "dev": pool[bn], "all": pool, "cfg": d["runs"][bn]["cfg"], "adapter": d["runs"][bn]["adapter"]}; save(d); log("OPT best:", d["decisions"]["opt_best"]["run"], pool[bn])
def r4():
    d = load(); cfgB = best_cfg(d); recipe = d["decisions"]["recipe"]; sd = d["decisions"].get("seeds", {})
    def spec(name, model, adapter, cfg):
        s = f"{name}={model},lora={adapter},case={cfg['case']}"; return s + (f",bos={cfg['bos']}" if cfg["bos"] else "")
    lms = [spec("shipped", "bigscience/bloom-560m", SHIPPED, BLOOM), spec("anchor", "bigscience/bloom-560m", d["runs"]["r0_anchor_s13"]["adapter"], BLOOM), spec("best", "bigscience/bloom-560m", d["runs"][recipe["run"]]["adapter"], cfgB)]
    if sd.get("soup5_adapter"): lms.append(spec("soup5", "bigscience/bloom-560m", sd["soup5_adapter"], cfgB))
    ob = d["decisions"].get("opt_best")
    if ob: lms.append(spec("opt_best", "facebook/opt-350m", ob["adapter"], ob["cfg"]))
    cmd = [PY, "-I", "../eval_lm_ksr.py", "--split", "dev", "--langs", "en", "--cpu", "v3", "--baseline", "v3:shipped", "--tag", "_bi", "--w-extra", "0.0", "0.03", "0.05", "0.2", "0.4", "--tau-extra", "0.7", "1.4", "--lms"] + lms
    log("KSR dev:", " ".join(lms));
    if A.dry_run: return
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="4"); r = subprocess.run(cmd, cwd=TRAIN, env=env, capture_output=True, text=True); open(f"{TRAIN}/logs/bi_ksr_dev.log", "w").write(r.stdout + r.stderr)
    p = f"{RES}/lm_ksr_bi_dev.json"; d = load()
    if os.path.exists(p): d["ksr_dev"] = json.load(open(p))["languages"]["en"]; save(d); log("KSR dev:", {k: (v["ksr5"], v.get("minus_baseline_ci95")) for k, v in d["ksr_dev"].items()})
    else: log("KSR dev FAILED, rc", r.returncode, r.stderr[-400:])
STEPS = {"r0": r0, "r1": r1, "r2": r2, "r3": r3, "r5": r5, "r4": r4}
if __name__ == "__main__":
    for s in A.steps: log(f"=== {s}"); STEPS[s]()
    log("ladder finished")
