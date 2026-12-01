#!/usr/bin/env python3
"""One-screen status of the long runs:   python3 aashay/train/status.py        (read-only; safe to run any time)
Shows the GPU queue (running / waiting / done), the current job's latest training numbers and ETA, CPU jobs (translation, benchmarks), GPU / CPU / RAM / disk use."""
import glob, json, os, re, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
def load(p, d):
    try: return json.load(open(p))
    except Exception: return d
def sh(cmd):
    try: return subprocess.check_output(cmd, shell=True, text=True, timeout=10).strip()
    except Exception: return ""
def tail(p, n=400):
    try: return open(p, errors="replace").read().splitlines()[-n:]
    except Exception: return []
q, st, s = load(f"{HERE}/queue.json", {"jobs": []}), load(f"{HERE}/queue_state.json", {"done": {}, "failed": {}}), load(f"{HERE}/status.json", {})
print(time.strftime("== %Y-%m-%d %H:%M:%S ==")); print("GPU queue:", s.get("state", "?"), "| updated", s.get("updated", "?"))
for j in q["jobs"]:
    n = j["name"]; mark = "DONE   " if n in st["done"] else "FAILED " if n in st["failed"] else "RUNNING" if s.get("job") == n and s.get("state") == "running" else "waiting"
    print(f"  [{mark}] {n}" + (f"   ({st['done'].get(n)})" if n in st["done"] else ""))
job = s.get("job")
if job and s.get("state") == "running":
    lg = tail(f"{HERE}/logs/{job}.log"); steps = [l for l in lg if re.search(r"\bstep \d+ loss", l)]; dev = [l.strip() for l in lg if "dev loss" in l or "char-ppl" in l]; em = [l.strip() for l in lg if "greedy exact-match" in l]
    cmd = next((j["cmd"] for j in q["jobs"] if j["name"] == job), ""); mins = re.search(r"--minutes\s+([\d.]+)", cmd); el = s.get("elapsed_min")
    tr = re.search(r"elapsed ([\d.]+)m", steps[-1]) if steps else None                    # the trainer's own clock (survives restarts), not this attempt's age
    if tr: el = float(tr.group(1))
    print(f"\ncurrent job: {job}, attempt {s.get('attempt')}, running {el} min" + (f" of {mins.group(1)} min -> ETA {time.strftime('%H:%M', time.localtime(time.time() + 60 * (float(mins.group(1)) - float(el))))}" if mins and el is not None else ""))
    if steps: print("  latest :", steps[-1].strip())
    if dev: print("  dev    :", dev[-1])
    if em: print("  greedy :", em[-1])
    best = [l for l in lg if "new best" in l]
    if best: print("  best   :", best[-1].strip())
print("\nCPU jobs:")
for line in sh("ps -eo pid,etime,pcpu,args --sort=-pcpu | grep -E 'mt_nllb|bench_|eval_|train_|run_queue' | grep -v grep | grep -v status.py").splitlines()[:8]: print("  ", line[:140])
for f in sorted(glob.glob(f"{HERE}/logs/mt_nllb_*.log")):
    last = [l for l in tail(f, 6) if re.search(r"\d+/\d+", l) or "kept" in l]
    if last: print("   ", os.path.basename(f), "->", last[-1].strip()[:150])
g = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits"); print("\nGPU      :", g and "util %s%%, %s / %s MiB, %s C" % tuple(x.strip() for x in g.split(",")))
print("CPU load :", sh("cut -d' ' -f1-3 /proc/loadavg"), "| threads", os.cpu_count()); mem = sh("free -g | awk '/Mem:/ {print $3\" GB used / \"$2\" GB total, \"$7\" GB available\"}'"); print("RAM      :", mem)
du = shutil.disk_usage("/"); print(f"Disk /   : {du.free / 2**30:.0f} GB free of {du.total / 2**30:.0f} GB")
