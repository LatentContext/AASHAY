"""Tier 4 (Phase B.5): machine-translate the TRAIN-side English AAC / conversational sentences into hi / mr / gu with NLLB-200-distilled-600M,
filter, label 'aac-mt'.  The existing hi/mr/gu AAC sets are themselves machine translations of English, so this adds more of the same style, which is what the
frozen test messages look like.  English dev/test sentences are NEVER translated; every output is blocked against the hi/mr/gu dev/test messages.
Filters: script (>= 90 % of letters in the target script, no Latin), repetition (no word >= 3 times, no repeated bigram), length ratio vs the source (0.5..2.6),
2..30 words, duplicates.  Nothing is mixed into dev/test.  Output:  corpora/<lang>/aac_mt.txt (normalised like the other corpora), aac_mt_pairs.tsv, corpora/MT_MANIFEST_<langs>.json
   python3 mt_nllb.py --langs hi mr gu --max 40000 [--device cuda] [--beam 3] [--batch 96]"""
import argparse, collections, json, os, re, sys, time, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); COR = os.path.join(HERE, "corpora")
ap = argparse.ArgumentParser(); ap.add_argument("--langs", nargs="+", default=["hi", "mr", "gu"]); ap.add_argument("--max", type=int, default=40000); ap.add_argument("--beam", type=int, default=3)
ap.add_argument("--batch", type=int, default=96); ap.add_argument("--device", default="cuda"); ap.add_argument("--model", default="facebook/nllb-200-distilled-600M"); ap.add_argument("--limit", type=int, default=0, help="smoke test: translate only N sentences")
a = ap.parse_args()
CODE = {"hi": "hin_Deva", "mr": "mar_Deva", "gu": "guj_Gujr"}
SCRIPT = {"hi": r"[ऀ-ॣ०-ॿ]+", "mr": r"[ऀ-ॣ०-ॿ]+", "gu": r"[઀-૰૱-૿]+"}; LETTERS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "gu": (0x0A80, 0x0AFF)}
def norm(t, lang): return " ".join(re.findall(SCRIPT[lang], unicodedata.normalize("NFC", t)))
def rd(lang, name):
    p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def script_share(t, lang):
    lo, hi = LETTERS[lang]; letters = [c for c in t if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / max(len(letters), 1)
def repeated(ws): return (ws and max(collections.Counter(ws).values()) >= 3) or any(c > 1 for c in collections.Counter(zip(ws, ws[1:])).values())
# English sources: train-side only (aac_train + conversational); order by length for efficient batching, deterministic
src = []; seen = set()
for name in ("aac_train", "conversational"):
    for s in rd("en", name):
        if s not in seen and 2 <= len(s.split()) <= 24: seen.add(s); src.append(s)
src = src[:a.max]; src = src[:a.limit] if a.limit else src; print(f"{len(src)} English source sentences", flush=True)
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
dev = torch.device(a.device); tok = AutoTokenizer.from_pretrained(a.model, src_lang="eng_Latn"); m = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
order = sorted(range(len(src)), key=lambda i: len(src[i])); manifest = {"model": a.model, "beam": a.beam, "sources": len(src), "languages": {}}
for lang in a.langs:
    t0 = time.time(); block = {norm(x, lang) for n in ("dev", "test") for x in rd(lang, n)}; out = [None] * len(src); bos = tok.convert_tokens_to_ids(CODE[lang])
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]; enc = tok([src[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        with torch.no_grad(): gen = m.generate(**enc, forced_bos_token_id=bos, num_beams=a.beam, max_new_tokens=72, no_repeat_ngram_size=3)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)): out[i] = t
        if (s // a.batch) % 50 == 0: print(f"  {lang}: {s + len(idx)}/{len(src)} {time.time()-t0:.0f}s", flush=True)
    drop = collections.Counter(); kept = []; seen_t = set()
    for e, t in zip(src, out):
        n = norm(t, lang); ws = n.split(); r = len(ws) / max(len(e.split()), 1)
        if not n: drop["empty"] += 1
        elif script_share(t, lang) < 0.9 or re.search(r"[A-Za-z]{2,}", t): drop["wrong_script"] += 1
        elif not 2 <= len(ws) <= 30: drop["length"] += 1
        elif not 0.5 <= r <= 2.6: drop["length_ratio"] += 1
        elif repeated(ws): drop["repetition"] += 1
        elif n in block: drop["dev_test_duplicate"] += 1
        elif n in seen_t: drop["duplicate"] += 1
        else: seen_t.add(n); kept.append((e, n))
    with open(f"{COR}/{lang}/aac_mt.txt", "w", encoding="utf-8") as f: f.write("".join(n + "\n" for _, n in kept))
    with open(f"{COR}/{lang}/aac_mt_pairs.tsv", "w", encoding="utf-8") as f: f.write("".join(f"{e}\t{n}\n" for e, n in kept))
    manifest["languages"][lang] = {"kept": len(kept), "dropped": dict(drop), "seconds": round(time.time() - t0), "origin": "aac-mt (NLLB-200-distilled-600M from English train-side text)"}
    print(lang, manifest["languages"][lang], flush=True); print("   e.g.", kept[:2], flush=True)
json.dump(manifest, open(f"{COR}/MT_MANIFEST_{'_'.join(a.langs)}.json", "w"), indent=1, ensure_ascii=False)
