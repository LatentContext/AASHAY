"""Build the phone bundle: code, in-domain text, compact n-gram indexes (built here, loaded in seconds on the phone) and PC-computed reference outputs
(next-word shortlists and word orders) that the phone must reproduce.  Pure-Python models only (the neural parts need a different runtime, see README_PHONE.md).
   python3 aashay/phone/build_bundle.py --out phone_bundle [--general 100000] [--calls 400] [--jumble 100] [--langs en hi mr gu]
Writes <out>/ and <out>.zip.  Refuses to touch an existing non-empty --out unless --overwrite (which only overwrites the files it creates)."""
import argparse, json, os, random, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AASHAY = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AASHAY, ".."))
sys.path.insert(0, AASHAY); sys.path.insert(0, os.path.join(ROOT, "indic-generative-aac", "backend"))
from aashay_lm import suffix, text, v3
P2 = v3.P2
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "phone_bundle")); ap.add_argument("--general", type=int, default=100000); ap.add_argument("--calls", type=int, default=400)
ap.add_argument("--jumble", type=int, default=100); ap.add_argument("--langs", nargs="+", default=["en", "hi", "mr", "gu"]); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
OUT = os.path.abspath(a.out)
if os.path.isdir(OUT) and os.listdir(OUT) and not a.overwrite: sys.exit(f"{OUT} exists and is not empty; use --overwrite to overwrite the files this script creates")
for d in ("", "aashay_lm", "index", "data"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
for f in ("__init__.py", "text.py", "ksr.py", "suffix.py", "jumble.py", "v3.py", "predictor_v2.py", "bundle.py", "cli.py"): shutil.copy(os.path.join(AASHAY, "aashay_lm", f), os.path.join(OUT, "aashay_lm", f))
shutil.copy(os.path.join(HERE, "phone_bench.py"), OUT)
if os.path.exists(os.path.join(HERE, "README_PHONE.md")): shutil.copy(os.path.join(HERE, "README_PHONE.md"), OUT)
COR = os.path.join(AASHAY, "data", "corpora")
def rd(lang, name): p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
manifest = {"general_cap": a.general, "languages": {}}
for lang in a.langs:
    t0 = time.time(); os.makedirs(os.path.join(OUT, "data", lang), exist_ok=True)
    aac, dev, test = rd(lang, "aac_train"), rd(lang, "dev"), rd(lang, "test"); block = {" ".join(P2.words_of(x, lang)) for x in dev + test}
    gen = rd(lang, "general"); random.Random(5).shuffle(gen); big = rd(lang, "conversational") + gen[:a.general] + aac + rd(lang, "aac_mt")
    sents = [s for s in (" ".join(P2.words_of(x, lang)) for x in big) if s and s not in block]
    ix = suffix.SuffixIndex([s.split() for s in sents], max_ctx=5); ix.save(os.path.join(OUT, "index", f"{lang}.idx"))
    open(os.path.join(OUT, "data", lang, "aac_train.txt"), "w", encoding="utf-8").write("".join(x + "\n" for x in aac)); open(os.path.join(OUT, "data", lang, "dev.txt"), "w", encoding="utf-8").write("".join(x + "\n" for x in dev))
    calls = set()                                                           # every (context, typed prefix) the KSR replay can ask for on the dev messages
    for msg in dev:
        ws = msg.split(" ")
        for i, w in enumerate(ws):
            wu = text.units(w)
            for typed in range(len(wu)): calls.add((tuple(ws[:i]), "".join(wu[:typed])))
    calls = random.Random(1).sample(sorted(calls), min(a.calls, len(calls)))
    json.dump([{"ctx": list(c), "prefix": p, "top5": []} for c, p in calls], open(os.path.join(OUT, f"calls_{lang}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    jitems = [json.loads(l) for l in open(os.path.join(AASHAY, "jumble", "data", f"{lang}_dev.jsonl"), encoding="utf-8")]
    jitems = [j for j in jitems if 3 <= j["n_units"] <= 10]; random.Random(2).shuffle(jitems)
    json.dump([{"units": j["jumbled"], "gold": j["gold"], "expected": []} for j in jitems[:a.jumble]], open(os.path.join(OUT, f"jumble_{lang}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    manifest["languages"][lang] = {"index_sentences": len(sents), "index_bytes": os.path.getsize(os.path.join(OUT, "index", f"{lang}.idx")), "calls": len(calls), "jumble_items": min(a.jumble, len(jitems)), "seconds": round(time.time() - t0)}
    print(lang, manifest["languages"][lang], flush=True)
json.dump(manifest, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=1)
print("computing PC reference outputs from the saved indexes (the same load path the phone uses) ...", flush=True)
subprocess.check_call([sys.executable, os.path.join(OUT, "phone_bench.py"), "--bundle", OUT, "--reference", "--langs", *a.langs], cwd=OUT)
shutil.make_archive(OUT, "zip", os.path.dirname(OUT), os.path.basename(OUT)); print("bundle:", OUT, "| zip:", OUT + ".zip", round(os.path.getsize(OUT + ".zip") / 2**20, 1), "MB")
