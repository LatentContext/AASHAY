"""Writes MODELS_MANIFEST.tsv: every model file that is part of this repository (path, bytes, sha256, role).  python3 aashay/tools/make_models_manifest.py [--check]"""
import hashlib, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROLES = [
    ("aashay/models_final/synth_en/s5_r32/adapter_final.pt", "English student LoRA adapter on BLOOM-560m (trained on OPT-generated text), proposed system, English"),
    ("aashay/models_final/bi2/o5_best_auto/adapter_final.pt", "OPT-350m LoRA adapter trained with our recipe (control and OPT-ours baseline), English"),
    ("aashay/models_final/opt_indic6/hi/adapter_final.pt", "OPT-350m LoRA fine-tune for Hindi (six-epoch run chosen on dev, results/opt_indic_adapter_choice.json)"),
    ("aashay/models_final/opt_indic6/mr/adapter_final.pt", "OPT-350m LoRA fine-tune for Marathi"),
    ("aashay/models_final/opt_indic6/gu/adapter_final.pt", "OPT-350m LoRA fine-tune for Gujarati"),
    ("aashay/models_final/rankers_final", "frozen learned re-rankers (25-feature MLP, numpy export) used by the cross-fit evaluation, one per language and view"),
    ("indic-generative-aac/backend/lm_adapters_proposed", "BLOOM-560m LoRA adapters (en, hi, mr, gu) served by the app when AAC_PREDICTOR=v3 (proposed system)"),
    ("indic-generative-aac/backend/rankers_proposed", "the same rankers as the app uses them"),
    ("indic-generative-aac/backend/lm_adapters", "shipped (current app) BLOOM-560m LoRA adapters"),
    ("indic-generative-aac/backend/lm_adapters_v3", "BLOOM-560m LoRA adapters of the jumble solver v3"),
]
def files():
    for path, role in ROLES:
        full = os.path.join(ROOT, path)
        for p in ([full] if os.path.isfile(full) else sorted(os.path.join(d, f) for d, _, fs in os.walk(full) for f in fs)):
            yield os.path.relpath(p, ROOT), role
def build():
    lines = ["path\tbytes\tsha256\trole"]
    for rel, role in files():
        h = hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
        lines.append(f"{rel}\t{os.path.getsize(os.path.join(ROOT, rel))}\t{h}\t{role}")
    return "\n".join(lines) + "\n"
if __name__ == "__main__":
    out = os.path.join(ROOT, "MODELS_MANIFEST.tsv"); text = build()
    if "--check" in sys.argv: ok = os.path.exists(out) and open(out, encoding="utf-8").read() == text; print("manifest matches" if ok else "manifest DIFFERS"); sys.exit(0 if ok else 1)
    open(out, "w", encoding="utf-8").write(text); print("wrote", out, text.count("\n") - 1, "files")
