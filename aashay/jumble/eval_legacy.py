"""The EXISTING word-order route of the app (the one that answers /api/unjumble without AAC_UNJUMBLE=v3), measured on the same frozen test sentences as the new system.
Exactly the call the endpoint makes:  suggest_word_order(words, language, llm._call_llm, hmm_engine.unjumble_model)  =  English help-construction rules -> the app's small LLM (Qwen2.5-0.5B-Instruct,
JSON list of chip numbers) -> the English HMM permutation decoder; Hindi, Marathi and Gujarati have only the LLM step.  The test items are shuffled (never the original order), so a route that returns no
suggestion scores 0 on them.  A fixed random sample per language (default 150, seed 0) keeps the run short; the paired comparison with the new system uses the same items.
   python3 -I eval_legacy.py [--n 150] [--langs en hi mr gu] [--timeout 20]
Writes results/legacy_route_test.json (per-item rows kept) and prints the table."""
import argparse, json, os, random, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); BACK = os.path.abspath(os.path.join(AAS, "..", "indic-generative-aac", "backend"))
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--timeout", type=int, default=20); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--split", default="test"); a = ap.parse_args()
sys.path.insert(0, BACK); os.chdir(BACK)
t0 = time.time(); from word_order import suggest_word_order; from hmm import hmm_engine; from llm import IndicLLM
llm = IndicLLM(); print(f"app modules and models loaded in {time.time() - t0:.0f}s; LLM on {llm.device}; English HMM decoder: {type(hmm_engine.unjumble_model).__name__}", flush=True)
class Timeout(Exception): pass
def on_alarm(*_): raise Timeout()
signal.signal(signal.SIGALRM, on_alarm); out = {"split": a.split, "n_per_language": a.n, "seed": a.seed, "timeout_s": a.timeout, "route": "suggest_word_order(words, language, llm._call_llm, hmm_engine.unjumble_model)", "languages": {}}
for lang in a.langs:
    items = [json.loads(l) for l in open(f"{AAS}/jumble/data/{lang}_{a.split}.jsonl", encoding="utf-8")]; random.Random(a.seed).shuffle(items); items = items[:a.n]; rows = []; t1 = time.time()
    for k, it in enumerate(items):
        t = time.time(); status = "timeout"; sentence = ""
        signal.alarm(a.timeout)
        try: res = suggest_word_order(list(it["jumbled"]), lang, llm._call_llm, hmm_engine.unjumble_model); status = res["status"]; sentence = res["sentence"]
        except Timeout: pass
        except Exception as e: status = "error:" + type(e).__name__
        finally: signal.alarm(0)
        rows.append({"id": it["id"], "units": len(it["jumbled"]), "status": status, "exact": sentence.split() == it["text"].split(), "seconds": round(time.time() - t, 3)})
        if k % 25 == 0: print(f"  {lang} {k}/{len(items)} exact so far {sum(r['exact'] for r in rows)}, {time.time() - t1:.0f}s", flush=True)
    st = {}
    for r in rows: st[r["status"]] = st.get(r["status"], 0) + 1
    e = {"items": len(rows), "exact_pct": round(100 * sum(r["exact"] for r in rows) / len(rows), 2), "status_counts": st, "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 3), "rows": rows}
    out["languages"][lang] = e; print(lang, {k: v for k, v in e.items() if k != "rows"}, flush=True)
json.dump(out, open(f"{AAS}/results/legacy_route_{a.split}.json", "w"), ensure_ascii=False); print("wrote results/legacy_route_test.json")
