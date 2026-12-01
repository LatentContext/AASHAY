"""Per-language mix of two jumble runs, exposed as ONE result tag so every later step (n-gram combination, candidate pool, LM rescoring, keep-your-order guard, adjudication sheets, report) runs unchanged.
   python3 -I make_mix_tag.py --tag _mix --map en:_v2 hi:_v3j mr:_v3j gu:_v3j [--force]
For every language it copies that language's result files from the source tag it is mapped to (never edits the sources):
   per_item_jumble_neural<src>_<split>_<lang>_beam<N>.json   (dev beam 4 and 8, test beam 8)      -> per_item_jumble_neural<tag>_...
   per_item_jumble_neural<src>identity_dev_<lang>_beam4.json, ...near_dev_..., (stability inputs)   -> ...<tag>identity..., ...<tag>near...
   per_item_jumble_pool<src>_<split>_<lang>.json                                                    -> per_item_jumble_pool<tag>_...
and merges the per-language blocks of jumble_neural<src>_{dev,test}.json, ...identity_dev.json, ...near_dev.json into jumble_neural<tag>_*.json.
results/MIX_MANIFEST<tag>.json records which source each language came from, the adapter files (sha256) and every copied file (sha256), so each number of the mixed system traces to a source run.
Why a mix exists at all: the single-checkpoint rule of compare_checkpoints.py keeps the first run (its English dev exact match is 2.25 points higher than the continuation's), but in Hindi, Marathi and
Gujarati the continuation is better with a paired 95% interval above 0; the mapping is the per-language choice printed by compare_checkpoints.py (decided on dev only).  Existing target files are not
overwritten unless --force (they are derived copies; nothing is ever deleted)."""
import argparse, hashlib, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); ROOT = os.path.join(HERE, "..", "train")
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_mix"); ap.add_argument("--map", nargs="+", required=True, help="lang:sourcetag, e.g. en:_v2 hi:_v3j"); ap.add_argument("--force", action="store_true")
ap.add_argument("--evidence", default="checkpoint_comparison_j3.json"); a = ap.parse_args()
mp = dict(x.split(":", 1) for x in a.map); LANGS = ["en", "hi", "mr", "gu"]; assert set(mp) == set(LANGS), f"map must cover {LANGS}"; assert a.tag not in set(mp.values()), "target tag must differ from the sources"
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def families(src, lang):                                                                             # (family, source file name template without tag, target template)
    return [(f"neural_{s}_beam{b}", f"per_item_jumble_neural{src}_{s}_{lang}_beam{b}.json", f"per_item_jumble_neural{a.tag}_{s}_{lang}_beam{b}.json") for s, b in (("dev", 4), ("dev", 8), ("test", 8))] + \
           [(f"{k}_dev_beam4", f"per_item_jumble_neural{src}{k}_dev_{lang}_beam4.json", f"per_item_jumble_neural{a.tag}{k}_dev_{lang}_beam4.json") for k in ("identity", "near")] + \
           [(f"pool_{s}", f"per_item_jumble_pool{src}_{s}_{lang}.json", f"per_item_jumble_pool{a.tag}_{s}_{lang}.json") for s in ("dev", "test")]
man = {"tag": a.tag, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "map": mp, "evidence": a.evidence, "adapters": {}, "files": [], "missing": [],
       "note": "per-language mix of jumble runs; selection on DEV only (see compare_checkpoints.py per_language_choice, a documented deviation from the single-checkpoint rule); both source systems are reported as well"}
for lang, src in mp.items():
    for fam, s, t in families(src, lang):
        ps, pt = f"{RES}/{s}", f"{RES}/{t}"
        if not os.path.exists(ps): man["missing"].append({"lang": lang, "family": fam, "source": s}); print("missing", s); continue
        if os.path.exists(pt) and not a.force and sha(pt) != sha(ps): sys.exit(f"{t} exists and differs from {s}; use --force to replace this derived file")
        if not os.path.exists(pt) or a.force: shutil.copyfile(ps, pt)
        man["files"].append({"lang": lang, "family": fam, "from": s, "to": t, "sha256": sha(pt)})
def merge(name_src, name_out):                                                                         # name_src: template with {src}, name_out: target file name
    out = None
    for lang, src in mp.items():
        p = f"{RES}/{name_src.format(src=src)}"
        if not os.path.exists(p): man["missing"].append({"lang": lang, "family": name_out, "source": os.path.basename(p)}); continue
        d = json.load(open(p, encoding="utf-8"))
        if out is None: out = {k: v for k, v in d.items() if k != "languages"}; out["languages"] = {}
        out["languages"][lang] = d["languages"][lang]; man["adapters"].setdefault(lang, {"source_tag": src, "adapter": d.get("adapter")})
    if out is None: return
    out["adapter"] = "per-language mix: " + ", ".join(f"{l}={mp[l]}" for l in LANGS); out["info"] = {"mix": mp, "note": "per-language mix of jumble runs, see MIX_MANIFEST" + a.tag + ".json"}
    json.dump(out, open(f"{RES}/{name_out}", "w"), indent=1, ensure_ascii=False); print("wrote", name_out, "languages", list(out["languages"]))
merge("jumble_neural{src}_dev.json", f"jumble_neural{a.tag}_dev.json"); merge("jumble_neural{src}_test.json", f"jumble_neural{a.tag}_test.json")
merge("jumble_neural{src}identity_dev.json", f"jumble_neural{a.tag}identity_dev.json"); merge("jumble_neural{src}near_dev.json", f"jumble_neural{a.tag}near_dev.json")
for lang, v in man["adapters"].items():
    p = os.path.join(ROOT, v["adapter"]) if v["adapter"] and not os.path.isabs(v["adapter"]) else v["adapter"]
    if p and os.path.exists(p): v["sha256"] = sha(p)
json.dump(man, open(f"{RES}/MIX_MANIFEST{a.tag}.json", "w"), indent=1); print("manifest:", f"MIX_MANIFEST{a.tag}.json", "| files copied/checked:", len(man["files"]), "| missing:", len(man["missing"]))
for m in man["missing"]: print("  MISSING", m)
