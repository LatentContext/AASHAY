"""PLAN_V2 lever L5 (English, GPU): synthetic in-domain messages from the OPT-350m adapter (teacher) for training the BLOOM-560m adapter (student).  OPT is used at training time only; BLOOM is what is deployed.
The adapters are trained without an end symbol, so every sample is a prompt of the first 0-6 words of a real TRAINING message followed by a sampled continuation of 6-14 tokens, cut at the last whole word
(prompts from dev/test messages are never used, samples equal to a dev/test message are dropped, exact copies of training messages are dropped so that the student sees new text).
   python3 -I gen_synth.py --teacher ADAPTER.pt --out ../data/corpora/en/synth_opt.txt [--n 60000] [--train-file aac_train_whole] [--temperature 1.0] [--top-p 0.95] [--seed 5]"""
import argparse, os, random, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); ROOT = os.path.abspath(os.path.join(AAS, "..")); sys.path.insert(0, AAS); sys.path.insert(0, f"{ROOT}/indic-generative-aac/backend")
ap = argparse.ArgumentParser(); ap.add_argument("--teacher", required=True); ap.add_argument("--lang", default="en"); ap.add_argument("--case", default="auto", choices=["auto", "lower"]); ap.add_argument("--bos", default=None); ap.add_argument("--tokens", default="6,14", help="min,max new tokens of a sample"); ap.add_argument("--model", default="facebook/opt-350m"); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=60000); ap.add_argument("--train-file", default="aac_train_whole")
ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--batch", type=int, default=192); ap.add_argument("--max-prompt-words", type=int, default=6)
ap.add_argument("--conv-frac", type=float, default=0.0, help="share of prompts taken from the conversational corpus (more diverse openings) instead of the AAC training messages"); ap.add_argument("--block-file", default="", help="further corpus file whose messages are never produced (e.g. the held-out fold of a cross-fitted teacher)"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--mem-frac", type=float, default=0.0); a = ap.parse_args()
import torch
from lm_scoring import lmscore
from aashay_lm import v3
P2 = v3.P2; lang = a.lang; COR = f"{AAS}/data/corpora/{lang}"; rng = random.Random(a.seed); torch.manual_seed(a.seed)
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
def rd(n): return [x.strip() for x in open(f"{COR}/{n}.txt", encoding="utf-8") if x.strip()] if os.path.exists(f"{COR}/{n}.txt") else []
if a.lang != "en" and a.train_file == "aac_train_whole": a.train_file = "aac_train"
norm = lambda s: " ".join(P2.words_of(s, lang)); train = [t for t in (norm(x) for x in rd(a.train_file)) if t]; conv = [t for t in (norm(x) for x in rd("conversational")) if len(t.split(" ")) >= 3] if a.conv_frac else []; block = {norm(x) for n in ("dev", "test") for x in rd(n)}; seen_train = set(train) | {t for t in (norm(x) for x in rd(a.block_file)) if t} if a.block_file else set(train)
dev = torch.device("cuda"); gm, tk, bos, pad = lmscore.load_generic(a.model, dev, None, a.teacher, a.bos); tk.padding_side = "left"
def prompt_of(msg):
    ws = msg.split(" "); k = rng.randint(0, min(a.max_prompt_words, len(ws) - 1)); return ws[:k]
out, seen = [], set(); t0 = time.time(); tries = 0; BAD = re.compile({"en": r"[^a-z' ]", "hi": r"[^\u0900-\u097F ]", "mr": r"[^\u0900-\u097F ]", "gu": r"[^\u0A80-\u0AFF ]"}[lang]); TMIN, TMAX = map(int, a.tokens.split(","))
while len(out) < a.n and tries < 4 * a.n // a.batch + 20:
    tries += 1; prompts = [prompt_of(rng.choice(conv) if (conv and rng.random() < a.conv_frac) else rng.choice(train)) for _ in range(a.batch)]; cased = [(lmscore.case_ctx(p) if a.case == "auto" else list(p)) if p else [] for p in prompts]
    enc = [[bos] + (tk(" ".join(c), add_special_tokens=False)["input_ids"] if c else []) for c in cased]; L = max(map(len, enc)); ids = torch.full((len(enc), L), pad, dtype=torch.long); att = torch.zeros((len(enc), L), dtype=torch.long)
    for i, e in enumerate(enc): ids[i, L - len(e):] = torch.tensor(e); att[i, L - len(e):] = 1
    n_new = rng.randint(TMIN, TMAX)
    with torch.no_grad(): g = gm.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), do_sample=True, temperature=a.temperature, top_p=a.top_p, max_new_tokens=n_new, pad_token_id=pad, eos_token_id=None)
    for i in range(len(enc)):
        txt = tk.decode(g[i, L:], skip_special_tokens=True); full = (" ".join(cased[i]) + " " + txt).strip() if cased[i] else txt.strip()
        full = norm(full.split("\n")[0]); ws = full.split(" ")
        if len(ws) > len(prompts[i]) + 1: ws = ws[:-1]                     # the last generated word may be cut by the token limit
        m = " ".join(ws)
        if not (3 <= len(ws) <= 25) or BAD.search(m) or m in seen or m in block or m in seen_train or any(ws[j] == ws[j + 1] == ws[min(j + 2, len(ws) - 1)] for j in range(len(ws) - 2)) or max(ws.count(w) for w in set(ws)) > 3: continue
        seen.add(m); out.append(m)
    if tries % 20 == 0: print(f"{time.time()-t0:.0f}s: {len(out)} messages after {tries} batches", flush=True)
    if a.limit and len(out) >= a.limit: break
open(a.out, "w", encoding="utf-8").write("\n".join(out[:a.n]) + "\n"); print(f"wrote {len(out[:a.n])} synthetic messages to {a.out} in {time.time()-t0:.0f}s; examples:"); [print("  ", m) for m in out[:12]]
