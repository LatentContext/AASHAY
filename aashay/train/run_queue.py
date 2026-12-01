#!/usr/bin/env python3
"""Sequential GPU job queue for the long runs (Phase A of the plan).  Survives the terminal (start it with  setsid nohup python3 run_queue.py &).
  * jobs live in train/queue.json and are RE-READ after every job, so new jobs can be appended while it runs;
  * a job may wait for another process to exit ("after_pid") and for free GPU memory ("min_free_gb"), so two jobs never fight for the card;
  * a failed job is retried (up to "retries") with --resume appended, so a crash costs at most the last checkpoint interval;
  * train/status.json is rewritten every 15 s (job, attempt, elapsed, GPU memory/utilisation, last log lines); finished jobs are listed in queue_state.json.
Job fields:  name, cmd (string, run through bash), retries (default 2), min_free_gb (default 0), after_pid (optional), critical (stop the queue if it fails)."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); QUEUE = f"{HERE}/queue.json"; STATE = f"{HERE}/queue_state.json"; STATUS = f"{HERE}/status.json"; LOGS = f"{HERE}/logs"
os.makedirs(LOGS, exist_ok=True)
def load(p, default):
    try: return json.load(open(p))
    except Exception: return default
def gpu():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=10).strip().split(",")
        return {"used_mb": int(o[0]), "total_mb": int(o[1]), "util": int(o[2])}
    except Exception: return {}
def alive(pid):
    try: os.kill(pid, 0); return os.popen(f"ps -o stat= -p {pid}").read().strip()[:1] != "Z"
    except OSError: return False
def tail(p, n=3):
    try: return open(p, errors="replace").read().strip().splitlines()[-n:]
    except Exception: return []
def status(**kw):
    s = load(STATUS, {}); s.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"), gpu=gpu()); json.dump(s, open(STATUS + ".tmp", "w"), indent=1); os.replace(STATUS + ".tmp", STATUS)
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
while True:
    q = load(QUEUE, {"jobs": []}); st = load(STATE, {"done": {}, "failed": {}})
    pending = [j for j in q["jobs"] if j["name"] not in st["done"] and j["name"] not in st["failed"]]
    if not pending:
        status(state="idle: no pending jobs");
        if q.get("exit_when_empty", False): break
        time.sleep(30); continue
    job = pending[0]; name = job["name"]; lp = f"{LOGS}/{name}.log"
    while job.get("after_pid") and alive(job["after_pid"]):
        status(state=f"waiting for pid {job['after_pid']} to exit before '{name}'"); time.sleep(15)
    while job.get("min_free_gb"):
        g = gpu()
        if not g or (g["total_mb"] - g["used_mb"]) / 1024 >= job["min_free_gb"]: break
        status(state=f"waiting for {job['min_free_gb']} GB free GPU memory before '{name}'"); time.sleep(20)
    ok = False
    for attempt in range(1, int(job.get("retries", 2)) + 2):
        cmd = job["cmd"] + (" --resume" if attempt > 1 and "--resume" not in job["cmd"] and job.get("resumable", True) else "")
        log(f"START {name} attempt {attempt}: {cmd}"); t0 = time.time()
        with open(lp, "a") as lf:
            lf.write(f"\n===== {time.strftime('%F %T')} attempt {attempt}: {cmd}\n"); lf.flush()
            p = subprocess.Popen(["bash", "-c", cmd], stdout=lf, stderr=subprocess.STDOUT, cwd=job.get("cwd", HERE), start_new_session=True)
            while p.poll() is None:
                status(state="running", job=name, attempt=attempt, pid=p.pid, elapsed_min=round((time.time() - t0) / 60, 1), log=lp, last_lines=tail(lp)); time.sleep(15)
        rc = p.returncode; log(f"END {name} attempt {attempt} rc={rc} after {(time.time()-t0)/60:.1f} min")
        if rc == 0: ok = True; break
        status(state=f"'{name}' failed rc={rc}, retrying in 20 s"); time.sleep(20)
    st = load(STATE, {"done": {}, "failed": {}}); (st["done"] if ok else st["failed"])[name] = time.strftime("%F %T"); json.dump(st, open(STATE, "w"), indent=1)
    if not ok and job.get("critical"): status(state=f"STOPPED: critical job '{name}' failed"); break
status(state="queue finished")
