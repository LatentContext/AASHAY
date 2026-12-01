"""On-device benchmark (Termux on the Realme GT 2 Pro) and the identical PC run.  Pure Python 3.10+, standard library only.
   python3 phone_bench.py --bundle . --langs en hi mr gu --out result_phone.json [--ksr 150] [--sustain-min 5] [--name realme_gt2pro]
Measures, per language:
  * cold load (saved n-gram index + in-domain models), peak RSS;
  * latency of the next-word shortlist (CPU stack, no neural LM): first pass over unseen queries, and a cached second pass; p50 / p95 / p99;
  * latency of the word-order solver (n-gram beam search over chips, beam 32 with equal-future hypotheses merged, the same call as Bundle.unjumble);
  * PARITY with the PC reference stored in the bundle (calls_<lang>.json, jumble_<lang>.json): identical top-5 words and identical chip order;
  * optionally KSR@5 on the first N dev messages (the PC value is stored too) and a sustained-load run that reports latency drift every 30 s (thermal throttling);
  * device facts: CPU model, cores, memory, Python, battery and thermal readings when the system allows reading them.
Nothing is downloaded or written outside --out."""
import argparse, json, os, platform, resource, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--bundle", default="."); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--out", default="result.json")
ap.add_argument("--ksr", type=int, default=0, help="also replay the first N dev messages and report KSR@5"); ap.add_argument("--sustain-min", type=float, default=0, help="sustained-load run (minutes) after the normal pass")
ap.add_argument("--name", default=platform.node() or "device"); ap.add_argument("--reference", action="store_true", help="PC mode: (re)write the expected outputs into the bundle instead of comparing"); a = ap.parse_args()
B = os.path.abspath(a.bundle); sys.path.insert(0, B)
from aashay_lm import suffix, jumble, ksr, v3
P2 = v3.P2
def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
def pct(xs, p): xs = sorted(xs); return round(xs[min(len(xs) - 1, int(p / 100.0 * len(xs)))], 3) if xs else None
def stats(ms): return {"n": len(ms), "mean_ms": round(sum(ms) / len(ms), 3) if ms else None, "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95), "p99_ms": pct(ms, 99), "max_ms": round(max(ms), 3) if ms else None}
def sh(cmd):
    try: return subprocess.check_output(cmd, shell=True, text=True, timeout=8, stderr=subprocess.DEVNULL).strip()
    except Exception: return ""
def device():
    cpu = ""
    try:
        for l in open("/proc/cpuinfo"):
            if l.lower().startswith(("model name", "hardware")): cpu = l.split(":", 1)[1].strip(); break
    except Exception: pass
    mem = ""
    try: mem = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split(":")[1].strip()
    except Exception: pass
    d = {"name": a.name, "machine": platform.machine(), "system": platform.platform(), "python": sys.version.split()[0], "cpu": cpu, "cores": os.cpu_count(), "mem_total": mem}
    for k in ("ro.product.model", "ro.soc.model", "ro.build.version.release"): d[k] = sh(f"getprop {k}")
    return d
def thermal():
    out = {}
    for i in range(0, 40):
        try: out[f"zone{i}"] = int(open(f"/sys/class/thermal/thermal_zone{i}/temp").read().strip()) / 1000.0
        except Exception: continue
    b = sh("termux-battery-status");
    try: out["battery"] = json.loads(b) if b else None
    except Exception: out["battery"] = None
    return out
def rd(path): return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
res = {"device": device(), "thermal_start": thermal(), "bundle": B, "languages": {}}; t_all = time.perf_counter()
for lang in a.langs:
    r = res["languages"][lang] = {}; t0 = time.perf_counter()
    G = suffix.SuffixIndex.load(f"{B}/index/{lang}.idx"); t1 = time.perf_counter(); M = v3.V3(lang, rd(f"{B}/data/{lang}/aac_train.txt"), G=G); t2 = time.perf_counter()
    r["cold_load"] = {"index_s": round(t1 - t0, 2), "models_s": round(t2 - t1, 2), "total_s": round(t2 - t0, 2), "peak_rss_mb": round(rss_mb(), 1), "index_positions": G.n, "vocab": len(M.words)}
    pred = M.predictor(); lp = jumble.unit_logp_interp(G, cap=5, D=0.95)
    calls = json.load(open(f"{B}/calls_{lang}.json", encoding="utf-8")); items = json.load(open(f"{B}/jumble_{lang}.json", encoding="utf-8"))
    # next-word shortlist: pass 1 = unseen queries, pass 2 = the same queries again (all caches warm)
    first, second, bad = [], [], 0
    for c in calls:
        t = time.perf_counter(); top = pred(c["ctx"], c["prefix"], 5); first.append((time.perf_counter() - t) * 1000)
        if a.reference: c["top5"] = top
        elif top != c["top5"]: bad += 1
    for c in calls:
        t = time.perf_counter(); pred(c["ctx"], c["prefix"], 5); second.append((time.perf_counter() - t) * 1000)
    r["next_word"] = {"first_pass": stats(first), "cached_pass": stats(second), "parity_mismatches": None if a.reference else bad, "calls": len(calls)}
    ms, bad = [], 0
    for it in items:
        t = time.perf_counter(); best = list(jumble.beam(lp, list(it["units"]), 32, ctx=5)); ms.append((time.perf_counter() - t) * 1000)
        if a.reference: it["expected"] = best
        elif best != it["expected"]: bad += 1
    r["jumble"] = {"latency": stats(ms), "parity_mismatches": None if a.reference else bad, "items": len(items), "mean_units": round(sum(len(i["units"]) for i in items) / len(items), 1)}
    if a.reference:
        json.dump(calls, open(f"{B}/calls_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False); json.dump(items, open(f"{B}/jumble_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if a.ksr:
        msgs = rd(f"{B}/data/{lang}/dev.txt")[:a.ksr]; t = time.perf_counter(); lit = cost = 0
        for m in msgs: l_, c_ = ksr.replay(m, pred); lit += l_; cost += c_
        r["ksr5"] = {"messages": len(msgs), "ksr5": round(100.0 * (lit - cost) / lit, 2), "seconds": round(time.perf_counter() - t, 1)}
    r["peak_rss_mb_after"] = round(rss_mb(), 1); print(lang, json.dumps(r), flush=True)
if a.sustain_min and not a.reference:                                   # sustained load: same queries over and over, latency per 30 s window
    lang = a.langs[0]; M = v3.V3(lang, rd(f"{B}/data/{lang}/aac_train.txt"), G=suffix.SuffixIndex.load(f"{B}/index/{lang}.idx")); pred = M.predictor(); calls = json.load(open(f"{B}/calls_{lang}.json", encoding="utf-8"))
    t_end = time.time() + 60 * a.sustain_min; win, wins, w0, n = [], [], time.time(), 0
    while time.time() < t_end:
        c = calls[n % len(calls)]; n += 1; M._pool.clear(); G = M.G; G._cache.clear()   # defeat the caches so every query does real work
        t = time.perf_counter(); pred(c["ctx"], c["prefix"], 5); win.append((time.perf_counter() - t) * 1000)
        if time.time() - w0 >= 30: wins.append({"t_s": round(time.time() - (t_end - 60 * a.sustain_min)), "p50_ms": pct(win, 50), "p95_ms": pct(win, 95), "n": len(win), "temps": {k: v for k, v in list(thermal().items())[:4]}}); win, w0 = [], time.time(); print("  sustained", wins[-1], flush=True)
    res["sustained"] = {"language": lang, "windows": wins, "queries": n}
res["thermal_end"] = thermal(); res["total_s"] = round(time.perf_counter() - t_all, 1); res["peak_rss_mb"] = round(rss_mb(), 1)
if not a.reference: json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("wrote", a.out)
else: print("reference outputs written into", B)
