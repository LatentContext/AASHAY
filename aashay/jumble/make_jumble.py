"""Phase J.1 jumble dataset generator.  Deterministic: shuffle seed = hash(language, sentence, mode, k).  Multiset preserved, never equal to the gold order,
sentences with fewer than two distinct units are skipped and counted.  Modes: 'word' (every token is a unit) and 'chunk' (units from chunker.py).
Tiers by unit count: tiny 2, basic 3-5, intermediate 6-9, hard 10+.  Test/dev jumbles come from the frozen dev/test sentences; train from de-duplicated sources.
  python3 aashay/jumble/make_jumble.py [--per-sentence 2] [--max-train 400000]"""
import argparse, hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(__file__)); from chunker import chunks
HERE = os.path.dirname(os.path.abspath(__file__)); COR = os.path.join(HERE, "..", "data", "corpora"); OUT = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
def tier(n): return "tiny" if n == 2 else "basic" if n <= 5 else "intermediate" if n <= 9 else "hard"
def make(lang, sent, mode, k):
    toks = sent.split(); units = [(t,) for t in toks] if mode == "word" else chunks(toks, lang)
    if len(set(units)) < 2: return None
    seed = int(hashlib.sha256(f"{lang}|{sent}|{mode}|{k}".encode()).hexdigest()[:12], 16); rng = random.Random(seed)
    for _ in range(20):
        sh = units[:]; rng.shuffle(sh)
        if sh != units: break
    else: return None
    return {"lang": lang, "mode": mode, "tier": tier(len(units)), "n_units": len(units), "n_words": len(toks),
            "jumbled": [" ".join(u) for u in sh], "gold": [" ".join(u) for u in units], "text": sent}
ap = argparse.ArgumentParser(); ap.add_argument("--per-sentence", type=int, default=2); ap.add_argument("--max-train", type=int, default=400000); a = ap.parse_args()
stats = {}
for lang in ("en", "hi", "mr", "gu"):
    srcs = {"train": ["aac_train", "conversational", "general"], "dev": ["dev"], "test": ["test"]}
    for split, names in srcs.items():
        rows, skipped, seen = [], 0, set(); rng = random.Random(7)
        for name in names:
            p = f"{COR}/{lang}/{name}.txt"
            if not os.path.exists(p): continue
            lines = [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
            if split == "train" and name == "general": rng.shuffle(lines); lines = lines[:80000]    # cap the non-conversational tier
            for s in lines:
                if s in seen: continue
                seen.add(s)
                for k in range(a.per_sentence if split == "train" else 1):
                    for mode in (("word", "chunk") if split != "train" else (("word", "chunk")[k % 2],)):
                        r = make(lang, s, mode, k)
                        if r: r.update(split=split, source=name, id=f"{lang}-{split}-{len(rows)}"); rows.append(r)
                        else: skipped += 1
        if split == "train" and len(rows) > a.max_train: random.Random(1).shuffle(rows); rows = rows[:a.max_train]
        with open(f"{OUT}/{lang}_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        from collections import Counter
        stats[f"{lang}/{split}"] = {"items": len(rows), "skipped": skipped, "tiers": dict(Counter(r["tier"] for r in rows)), "modes": dict(Counter(r["mode"] for r in rows))}
        print(lang, split, stats[f"{lang}/{split}"], flush=True)
json.dump(stats, open(f"{OUT}/STATS.json", "w"), indent=1)
