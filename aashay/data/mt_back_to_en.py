"""OPTIONAL, not run by default (quality is mixed: spoken Indic fragments give fragmentary English; use only with an LM fluency filter and check dev).
English augmentation (Phase B.5b): back-translate TRAIN-side Hindi / Marathi / Gujarati conversational sentences into English with NLLB-200-distilled-600M.
English is the language with the least training text (34k sentences) and over-fits first; this adds new, fluent English sentences about everyday topics.
Sources: corpora/<lang>/conversational.txt (IndicVoices 'Conversation' scenario, train side only, already blocked against dev/test), 4..16 words, a fixed deterministic sample.
Filters: Latin script (>= 90 % of letters), 3..24 words, no word repeated 3+ times / no repeated bigram, length ratio 0.5..2.5 vs the source, duplicates, and
blocked against the English dev/test messages.  Output (normalised like corpora/en: lower case, [a-z']+): corpora/en/aac_mt_back_<lang>.txt + .tsv pairs + MT_BACK_MANIFEST_<lang>.json.
Origin label: en-mt-back (never mixed into dev/test).
   python3 mt_back_to_en.py --lang hi --max 12000 [--device cpu] [--beam 2] [--batch 32]"""
import argparse, collections, json, os, random, re, time, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); COR = os.path.join(HERE, "corpora")
ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True, choices=["hi", "mr", "gu"]); ap.add_argument("--max", type=int, default=12000); ap.add_argument("--beam", type=int, default=2)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--device", default="cpu"); ap.add_argument("--model", default="facebook/nllb-200-distilled-600M"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
CODE = {"hi": "hin_Deva", "mr": "mar_Deva", "gu": "guj_Gujr"}
def norm_en(t):
    t = unicodedata.normalize("NFC", t).lower().replace("’", "'"); t = re.sub(r"\s+n't", "n't", t); t = re.sub(r"\s+'(?=[a-z])", "'", t)      # NLLB spaces contractions: "do n't", "we 're"
    return " ".join(re.findall(r"[a-z']+", t))
def rd(lang, name):
    p = f"{COR}/{lang}/{name}.txt"; return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
def latin_share(t): L = [c for c in t if c.isalpha()]; return sum("a" <= c.lower() <= "z" for c in L) / max(len(L), 1)
def repeated(ws): return (ws and max(collections.Counter(ws).values()) >= 3) or any(c > 1 for c in collections.Counter(zip(ws, ws[1:])).values())
src = [s for s in rd(a.lang, "conversational") if 4 <= len(s.split()) <= 16]; random.Random(13).shuffle(src); src = src[:a.max]; src = src[:a.limit] if a.limit else src
print(f"{len(src)} {a.lang} source sentences", flush=True)
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
dev = torch.device(a.device); tok = AutoTokenizer.from_pretrained(a.model, src_lang=CODE[a.lang]); m = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval()
order = sorted(range(len(src)), key=lambda i: len(src[i])); out = [None] * len(src); bos = tok.convert_tokens_to_ids("eng_Latn"); t0 = time.time()
for s in range(0, len(order), a.batch):
    idx = order[s:s + a.batch]; enc = tok([src[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
    with torch.no_grad(): gen = m.generate(**enc, forced_bos_token_id=bos, num_beams=a.beam, max_new_tokens=64, no_repeat_ngram_size=3)
    for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)): out[i] = t
    if (s // a.batch) % 50 == 0: print(f"  {s + len(idx)}/{len(src)} {time.time()-t0:.0f}s", flush=True)
block = {norm_en(x) for n in ("dev", "test") for x in rd("en", n)}; drop = collections.Counter(); kept = []; seen = set()
for hs, t in zip(src, out):
    n = norm_en(t); ws = n.split(); r = len(ws) / max(len(hs.split()), 1)
    if not n: drop["empty"] += 1
    elif latin_share(t) < 0.9: drop["not_latin"] += 1
    elif not 3 <= len(ws) <= 24: drop["length"] += 1
    elif not 0.5 <= r <= 2.5: drop["length_ratio"] += 1
    elif repeated(ws): drop["repetition"] += 1
    elif n in block: drop["dev_test_duplicate"] += 1
    elif n in seen: drop["duplicate"] += 1
    else: seen.add(n); kept.append((hs, n))
open(f"{COR}/en/aac_mt_back_{a.lang}.txt", "w", encoding="utf-8").write("".join(n + "\n" for _, n in kept)); open(f"{COR}/en/aac_mt_back_{a.lang}.tsv", "w", encoding="utf-8").write("".join(f"{h}\t{n}\n" for h, n in kept))
man = {"source_language": a.lang, "model": a.model, "beam": a.beam, "sources": len(src), "kept": len(kept), "dropped": dict(drop), "seconds": round(time.time() - t0), "origin": "en-mt-back (NLLB, train-side IndicVoices conversation)"}
json.dump(man, open(f"{COR}/en/MT_BACK_MANIFEST_{a.lang}.json", "w"), indent=1, ensure_ascii=False); print(man, flush=True); print("   e.g.", kept[:3], flush=True)
