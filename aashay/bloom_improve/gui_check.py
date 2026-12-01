"""Live check of the running GUI backend (the calls the browser makes): /api/models, /predict_next in the four languages, /api/unjumble in the four languages, latency of every call.
FUNCTIONAL check only: the app's own models are built from all shipped AAC sentences (they include the dev and test messages), so hit rates measured here would be inflated; the measured comparison
with the baselines (train-only builds, test messages used once) is aashay/results/PROPOSED_VS_BASELINES.md.
   python3 -I gui_check.py [--url http://localhost:8000] [--out ../results/gui_check_proposed.json] [--repeat 3]"""
import argparse, http.cookiejar, json, os, random, statistics, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); COR = f"{AAS}/data/corpora"
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://localhost:8000"); ap.add_argument("--out", default=""); ap.add_argument("--repeat", type=int, default=3, help="every request is sent this many times (first = cold, the rest are warm; the cache of the language model makes repeats faster)")
ap.add_argument("--n", type=int, default=6, help="messages per language"); ap.add_argument("--user", default=os.environ.get("AAC_TEST_USER", ""), help="an account on your server"); ap.add_argument("--password", default=os.environ.get("AAC_TEST_PASSWORD", ""))
ap.add_argument("--wait", type=int, default=0, help="seconds to wait until the opt-in models report ready (they build in the background after start-up)"); a = ap.parse_args()
jar = http.cookiejar.CookieJar(); opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))        # the GUI is behind an account gate: sign in once, keep the session cookie like the browser
def call(path, body=None, timeout=120):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"}); t = time.perf_counter()
    with opener.open(req, timeout=timeout) as r: out = json.loads(r.read().decode())
    return out, 1000 * (time.perf_counter() - t)
call("/api/auth/login", {"username": a.user, "password": a.password})
t_wait = time.time()
while a.wait:
    info, _ = call("/api/models"); v3, lm, uj = info["predictor_v3"], info["lm_rerank"], info["unjumble_v3"]
    ready = (len(v3["languages_ready"]) == 4 or info["predictor_mode"] != "v3") and (lm["ready"] or lm.get("failed")) and (uj["neural_ready"] or uj["neural_failed"] or info["unjumble_mode"] != "v3") and (len(uj["count_ready"]) == 4 or info["unjumble_mode"] != "v3")
    print(f"{time.time() - t_wait:4.0f}s  v3 ready: {v3['languages_ready']}  LM ready: {lm['ready']}  word-order neural: {uj['neural_ready']}  count engines: {uj['count_ready']}", flush=True)
    if ready or time.time() - t_wait > a.wait: break
    time.sleep(15)
rep = {"url": a.url, "models": None, "predict": {}, "unjumble": {}}
info, _ = call("/api/models"); rep["models"] = info
print("predictor mode:", info["predictor_mode"], "| word-order mode:", info["unjumble_mode"], "| adapters:", info["lm_rerank"].get("adapters_dir"), info["lm_rerank"].get("adapters"), "| LM ready:", info["lm_rerank"].get("ready"), info["lm_rerank"].get("failed") or "")
print("v3 languages ready:", info["predictor_v3"]["languages_ready"], "| rankers:", info["predictor_v3"]["rankers_loaded"], "| synthetic text:", info["predictor_v3"]["synthetic_text"], "| word-order neural ready:", info["unjumble_v3"]["neural_ready"], info["unjumble_v3"]["neural_failed"] or "", "| GPU:", info.get("gpu"))
rnd = random.Random(7); cold, warm = [], []
for lang in ("en", "hi", "mr", "gu"):
    msgs = [l.strip() for l in open(f"{COR}/{lang}/dev.txt", encoding="utf-8") if 4 <= len(l.split()) <= 9]; rnd.shuffle(msgs); msgs = msgs[:a.n]; rows = []
    for m in msgs:
        ws = m.split(" "); k = min(len(ws) - 1, 2)
        for ctx, prefix, true in ((ws[:k], "", ws[k]), (ws[:k], ws[k][:1], ws[k])):          # next word with nothing typed, and with the first letter typed
            times = []
            for i in range(a.repeat):
                out, ms = call("/predict_next", {"language": lang, "context": " ".join(ctx), "current_words": ctx, "prefix": prefix}); times.append(ms)
            words = [p["word"] for p in out["predictions"]][:5]; src = sorted({p.get("source", "") for p in out["predictions"][:5]})
            rows.append({"context": ctx, "prefix": prefix, "true": true, "top5": words, "sources": src, "ms_first": round(times[0], 1), "ms_repeat": round(statistics.median(times[1:]), 1) if len(times) > 1 else None})
            cold.append(times[0]); warm += times[1:]
    rep["predict"][lang] = rows
    print(f"\n[{lang}] next word (context | typed -> top 5 | answer source)")
    for r in rows: print("  ", " ".join(r["context"]) or "(start)", "|", r["prefix"] or "-", "->", r["top5"], r["sources"], f'{r["ms_first"]:.0f} ms')
    jm = []
    for m in msgs:
        ws = m.split(" ")
        for _ in range(20):
            sh = ws[:]; rnd.shuffle(sh)
            if sh != ws: break
        out, ms = call("/api/unjumble", {"language": lang, "context": " ".join(sh), "current_words": sh}); got = out.get("unjumbled") or out.get("words") or []
        jm.append({"jumbled": sh, "original": ws, "answer": got, "exact": got == ws, "status": out.get("status"), "engine": out.get("engine", "legacy"), "ms": round(ms, 1)})
    rep["unjumble"][lang] = jm; print(f"[{lang}] word order (jumbled -> answer | engine)")
    for r in jm: print("  ", " ".join(r["jumbled"]), "->", " ".join(r["answer"]), "|", r["engine"], r["status"], "exact" if r["exact"] else "-", f'{r["ms"]:.0f} ms')
rep["latency_ms"] = {"predict_next_first": {"median": round(statistics.median(cold), 1), "p95": round(sorted(cold)[int(.95 * (len(cold) - 1))], 1)}, "predict_next_repeat": ({"median": round(statistics.median(warm), 1), "p95": round(sorted(warm)[int(.95 * (len(warm) - 1))], 1)} if warm else None)}
print("\nlatency of /predict_next, ms:", rep["latency_ms"])
if a.out: json.dump(rep, open(a.out, "w"), ensure_ascii=False, indent=1)
