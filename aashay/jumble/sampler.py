"""On-the-fly jumble sampler for training (Phase J, run 2).  Unlimited fresh shuffles of the TRAIN-side sentences instead of a fixed file:
  language (equal)  ->  tier (AAC-like mix)  ->  mode (word | chunk)  ->  source (aac_train | conversational | general)  ->  sentence  ->  new shuffle
* never equal to the gold order, multiset of units preserved, sentences with < 2 distinct units skipped;
* sentences that match any dev/test message after normalisation are BLOCKED (no leakage);
* units / tiers exactly as make_jumble.py (tiny 2, basic 3-5, intermediate 6-9, hard 10+), so train, dev and test mean the same thing.
Usage:  S = Sampler(general_cap=0);  row = S.sample(rng)   ->  {"lang","mode","tier","jumbled":[...],"text":"..."}"""
import os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from chunker import chunks
COR = os.path.join(HERE, "..", "data", "corpora"); LANGS = ("en", "hi", "mr", "gu"); TIERS = ("tiny", "basic", "intermediate", "hard")
# test-like (AAC messages are short) with extra weight on the long end for robustness
TIER_P = {"tiny": 0.06, "basic": 0.38, "intermediate": 0.34, "hard": 0.22}
SOURCE_W = {"aac_train": 0.20, "conversational": 0.45, "general": 0.35}
def tier_of(n): return "tiny" if n == 2 else "basic" if 3 <= n <= 5 else "intermediate" if 6 <= n <= 9 else "hard" if n >= 10 else None
def norm_key(s): return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower().replace("’", "'"))).strip()
def _read(lang, name):
    p = f"{COR}/{lang}/{name}.txt"
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

class Sampler:
    def __init__(self, langs=LANGS, general_cap=0, max_units=26, tier_p=None, source_w=None, verbose=True, lang_w=None, en_aac_w=None, identity_p=0.0, near_p=0.0, lang_source_w=None):
        self.lang_source_w = lang_source_w or {}; self.identity_p = identity_p; self.near_p = near_p; self.lang_w = lang_w; self.en_aac_w = en_aac_w; self.langs = tuple(langs); self.tier_p = tier_p or TIER_P; self.source_w = source_w or SOURCE_W; self.sent = {}; self.idx = {}; self.blocked = {}
        for lang in self.langs:
            block = {norm_key(x) for n in ("dev", "test") for x in _read(lang, n)}; self.sent[lang] = {}; nb = 0
            for src in self.source_w:
                L = _read(lang, src)
                if src == "general" and general_cap: L = random.Random(5).sample(L, min(general_cap, len(L)))
                keep = []
                for s in L:
                    if norm_key(s) in block: nb += 1
                    else: keep.append(s)
                self.sent[lang][src] = keep
                for mode in ("word", "chunk"):
                    for i, s in enumerate(keep):
                        toks = s.split(); n = len(toks) if mode == "word" else len(chunks(toks, lang)); t = tier_of(n)
                        if t and n <= max_units: self.idx.setdefault((lang, mode, t, src), []).append(i)
            self.blocked[lang] = nb
            if verbose: print(f"[sampler] {lang}: " + " ".join(f"{src}={len(v)}" for src, v in self.sent[lang].items()) + f"  blocked(dev/test dup)={nb}", flush=True)

    def _shuffle(self, rng, lang, s, mode):
        toks = s.split(); units = [(t,) for t in toks] if mode == "word" else chunks(toks, lang)
        if len(set(units)) < 2: return None
        u = rng.random()
        if u < self.identity_p: return [" ".join(x) for x in units], len(units)                       # already in order: the answer is the input (stability)
        if u < self.identity_p + self.near_p:                                                           # almost in order: 1-3 adjacent swaps (a user's own attempt)
            for _ in range(10):
                sh = units[:]
                for _ in range(rng.choice((1, 2, 3))): i = rng.randrange(len(sh) - 1); sh[i], sh[i + 1] = sh[i + 1], sh[i]
                if sh != units: return [" ".join(x) for x in sh], len(units)
        for _ in range(20):
            sh = units[:]; rng.shuffle(sh)
            if sh != units: return [" ".join(u) for u in sh], len(units)
        return None

    def sample(self, rng, lang=None, tier=None):
        lang = lang or (rng.choices(self.langs, [self.lang_w[l] for l in self.langs])[0] if self.lang_w else rng.choice(self.langs))
        while True:
            t = tier or rng.choices(TIERS, [self.tier_p[x] for x in TIERS])[0]; mode = rng.choice(("word", "chunk"))
            lw = self.lang_source_w.get(lang, {})                                                       # per-language source weights (override the global ones)
            srcs = [(src, lw[src] if src in lw else (self.en_aac_w if (lang == "en" and src == "aac_train" and self.en_aac_w is not None) else w)) for src, w in self.source_w.items() if self.idx.get((lang, mode, t, src))]
            if not srcs: continue
            src = rng.choices([s for s, _ in srcs], [w for _, w in srcs])[0]; i = rng.choice(self.idx[(lang, mode, t, src)]); s = self.sent[lang][src][i]
            r = self._shuffle(rng, lang, s, mode)
            if r: return {"lang": lang, "mode": mode, "tier": t, "n_units": r[1], "jumbled": r[0], "text": s, "source": src}
