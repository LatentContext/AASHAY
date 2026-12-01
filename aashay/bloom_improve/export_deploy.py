"""Builds the folders the GUI backend loads for the PROPOSED system (opt-in, the default app is untouched):
   indic-generative-aac/backend/lm_adapters_proposed/{en,hi,mr,gu}.pt   one LoRA adapter per language, all of rank 64 (lm_rerank.py loads one rank per folder)
        en  = the BLOOM-560m student of the OPT-generated text (train/ckpt/synth_en/s5_r32, rank 32, padded with zero columns/rows to rank 64: the product A @ B, i.e. the weights, is unchanged - checked here)
        hi mr gu = the stage-1+2 adapters (train/ckpt/lm_adapters_v3/<lang>.pt, rank 64)
   indic-generative-aac/backend/rankers_proposed/{en,hi,mr,gu}.npz       learned re-rankers exported by crossfit_final.py --save-ranker (train/ckpt/rankers/<lang>.npz), copied when they exist
   MANIFEST.json in both folders: source path, sha256, rank, what was done.
   python3 -I export_deploy.py [--only adapters|rankers]"""
import argparse, hashlib, json, os, shutil, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); CK = f"{AAS}/train/ckpt"; BE = f"{ROOT}/indic-generative-aac/backend"
ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); a = ap.parse_args()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def load(p): s = torch.load(p, map_location="cpu"); return s["lora"] if isinstance(s, dict) and "lora" in s else s
def pad_to(s, rank):
    out, r0 = {}, None
    for k, v in s.items():
        if k.endswith(".A"): r0 = v.shape[1]; out[k] = torch.cat([v, v.new_zeros(v.shape[0], rank - v.shape[1])], 1) if v.shape[1] < rank else v
        elif k.endswith(".B"): out[k] = torch.cat([v, v.new_zeros(rank - v.shape[0], v.shape[1])], 0) if v.shape[0] < rank else v
        else: out[k] = v
    return out, r0
if a.only in ("", "adapters"):
    D = f"{BE}/lm_adapters_proposed"; os.makedirs(D, exist_ok=True); man = {"made": time.strftime("%Y-%m-%d %H:%M"), "files": {}}
    src = {"en": f"{CK}/synth_en/s5_r32/adapter_final.pt", **{l: f"{CK}/lm_adapters_v3/{l}.pt" for l in ("hi", "mr", "gu")}}
    for lang, p in src.items():
        s = load(p); padded, r0 = pad_to(s, 64); worst = 0.0
        for k in [k for k in s if k.endswith(".A")]:
            b = k[:-2] + ".B"; d = (s[k].float() @ s[b].float() - padded[k].float() @ padded[b].float()).abs().max().item(); worst = max(worst, d)
        assert worst == 0.0, (lang, worst)                                                         # zero columns/rows add exactly nothing to A @ B
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in padded.items()}, f"{D}/{lang}.pt")
        man["files"][lang] = {"source": os.path.relpath(p, ROOT), "source_sha256": sha(p), "source_rank": r0, "deployed_rank": 64, "padded": r0 != 64, "max_abs_weight_change": worst, "deployed_sha256": sha(f"{D}/{lang}.pt")}
        print(lang, "source rank", r0, "->", 64, "max |A@B change| =", worst)
    json.dump(man, open(f"{D}/MANIFEST.json", "w"), indent=1)
if a.only in ("", "rankers"):
    D = f"{BE}/rankers_proposed"; os.makedirs(D, exist_ok=True); man = {"made": time.strftime("%Y-%m-%d %H:%M"), "files": {}}
    for lang in ("en", "hi", "mr", "gu"):
        p = f"{CK}/rankers/{lang}.npz"
        if not os.path.exists(p): print(lang, "ranker not there yet:", p); continue
        shutil.copy(p, f"{D}/{lang}.npz"); man["files"][lang] = {"source": os.path.relpath(p, ROOT), "sha256": sha(f"{D}/{lang}.npz")}; print(lang, "ranker copied")
    json.dump(man, open(f"{D}/MANIFEST.json", "w"), indent=1)
