"""Word scoring with any Hugging Face causal LM, one definition for every model (the definition of indic-generative-aac/backend/lm_rerank.py):
   score(word | context) = log P(tokens of " " + word | start token + tokens of the context), summed over the word's tokens, no end symbol.
Two implementations that agree to float rounding (checked by selftest): scores_naive runs every candidate as a full sequence; scores_cached encodes the context once and runs only the candidate
tokens on top of its attention cache (about 4x less work).  Optional automatic casing (first letter of the sentence and the words I, I'm, I'll, I've, I'd)."""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ICASE = {"i": "I", "i'm": "I'm", "i'll": "I'll", "i've": "I've", "i'd": "I'd"}
def case_ctx(ctx):
    ws = [ICASE.get(w, w) for w in ctx]
    if ws: ws[0] = ws[0][:1].upper() + ws[0][1:]
    return ws
def case_cand(w, first): w = ICASE.get(w, w); return w[:1].upper() + w[1:] if first else w
def load_generic(model_id, dev, weights=None, lora=None, bos=None):
    """-> model, tokenizer, start-token id, pad id.  lora: our adapter (.pt), merged in memory, W' = W + 2 (A B)^T (alpha = 2 r in this project).
    bos: None = the tokenizer's own start token (BLOOM <s>, OPT </s>), 'eos' = its end token, or one literal token such as '</s>' (BLOOM was trained with </s> between documents and never saw <s>)"""
    tk = AutoTokenizer.from_pretrained(model_id); m = AutoModelForCausalLM.from_pretrained(weights or model_id, torch_dtype=torch.float32).to(dev).eval(); m.requires_grad_(False)
    if lora:
        s = torch.load(lora, map_location="cpu"); lo = s["lora"] if isinstance(s, dict) and "lora" in s else s
        for k in [k for k in lo if k.endswith(".A")]:
            lin = m.get_submodule(k[:-2])
            with torch.no_grad(): lin.weight += (2.0 * (lo[k].float() @ lo[k[:-2] + ".B"].float())).T.to(lin.weight.dtype).to(lin.weight.device)
    b = tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id
    if bos == "eos": b = tk.eos_token_id
    elif bos:
        ids = tk(bos, add_special_tokens=False)["input_ids"]; assert len(ids) == 1, f"start token {bos!r} is {len(ids)} tokens, need one"; b = ids[0]
    return m, tk, b, (tk.pad_token_id if tk.pad_token_id is not None else b)
def _prep(tk, bos, ctx, cands, case):
    c2 = case_ctx(ctx) if case == "auto" else list(ctx); cw = [case_cand(w, not ctx) for w in cands] if case == "auto" else list(cands)
    base = [bos] + (tk(" ".join(c2), add_special_tokens=False)["input_ids"] if c2 else []); ws = tk([(" " if c2 else "") + w for w in cw], add_special_tokens=False)["input_ids"]
    return base, ws
@torch.no_grad()
def scores_naive(m, tk, bos, pad, dev, ctx, cands, case="lower", chunk=64):
    base, ws = _prep(tk, bos, ctx, cands, case); out = [0.0] * len(cands)
    for s in range(0, len(cands), chunk):
        idx = list(range(s, min(s + chunk, len(cands)))); T = max(len(ws[i]) for i in idx); L = len(base) + T
        ids = torch.full((len(idx), L), pad, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx): f = base + ws[i]; ids[j, :len(f)] = torch.tensor(f); att[j, :len(f)] = 1
        h = m.base_model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state[:, len(base) - 1:L - 1]
        lp = torch.log_softmax(m.lm_head(h).float(), -1).gather(2, ids.to(dev)[:, len(base):L][..., None])[..., 0] * att.to(dev)[:, len(base):L].float()
        for j, i in enumerate(idx): out[i] = float(lp[j].sum())
    return out
@torch.no_grad()
def scores_cached(m, tk, bos, pad, dev, ctx, cands, case="lower", chunk=None):
    """Same scores as scores_naive, with the context encoded once.  Memory is capped for large vocabularies (BLOOM: 250k words): at most `budget` candidate positions go through the output layer
    at a time (about 60 MB of logits), cross-entropy is fused, and an out-of-memory error (another process on the same GPU) is retried after a pause, then with half the batch."""
    import time
    base, ws = _prep(tk, bos, ctx, cands, case)
    o = m.base_model(input_ids=torch.tensor([base], device=dev), use_cache=True)
    lp0 = torch.log_softmax(m.lm_head(o.last_hidden_state[:, -1]).float(), -1)[0]
    res = lp0[torch.tensor([w[0] for w in ws], device=dev)].tolist(); multi = sorted((i for i, w in enumerate(ws) if len(w) > 1), key=lambda i: len(ws[i]))
    V = m.config.vocab_size; budget = chunk or max(8, int(6e7 / (4 * V)))
    # attention-cache memory: the context cache is copied once per candidate of a batch (fp32 keys + values of every layer); models whose tokenizer splits a language into many byte tokens (OPT on Devanagari
    # or Gujarati) have contexts of hundreds of tokens, so the batch is also limited by this budget (only the grouping of candidates changes, not a score)
    kvb = 2 * getattr(m.config, "num_hidden_layers", 24) * m.config.hidden_size * 4; kv_budget = float(os.environ.get("AAC_SCORE_KV_GB", "0.6")) * 1e9
    def run(part):
        n = len(part); T = max(len(ws[i]) for i in part) - 1
        feed = torch.full((n, T), pad, dtype=torch.long); att = torch.zeros((n, len(base) + T), dtype=torch.long); att[:, :len(base)] = 1
        tgt = torch.zeros((n, T), dtype=torch.long); msk = torch.zeros((n, T))
        for j, i in enumerate(part):
            t = ws[i]; k = len(t) - 1; feed[j, :k] = torch.tensor(t[:-1]); att[j, len(base):len(base) + k] = 1; tgt[j, :k] = torch.tensor(t[1:]); msk[j, :k] = 1
        past = tuple((kk.repeat(n, 1, 1, 1), vv.repeat(n, 1, 1, 1)) for kk, vv in o.past_key_values)
        h = m.base_model(input_ids=feed.to(dev), attention_mask=att.to(dev), past_key_values=past).last_hidden_state
        nll = torch.nn.functional.cross_entropy(m.lm_head(h).reshape(n * T, -1), tgt.to(dev).reshape(-1), reduction="none").reshape(n, T)
        return ((-nll) * msk.to(dev)).sum(1).tolist()
    def safe(part, tries=0):
        try: return run(part)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); time.sleep(5 + 5 * tries)                      # another process on the card (the app's speech engine) may hold memory for a short while: wait it out (about 100 s in all) before halving the batch
            if tries < 6: return safe(part, tries + 1)
            if len(part) == 1: raise
            mid = len(part) // 2; return safe(part[:mid]) + safe(part[mid:])
    s = 0
    while s < len(multi):
        e = s + 1
        while e < len(multi) and (e + 1 - s) * (len(ws[multi[e]]) - 1) <= budget and e - s < 256 and (e + 1 - s) * (len(base) + len(ws[multi[e]])) * kvb <= kv_budget: e += 1
        part = multi[s:e]; s = e
        for i, v in zip(part, safe(part)): res[i] += v
    return res
def selftest(model_id, dev="cpu", weights=None, lora=None, case="lower"):
    m, tk, bos, pad = load_generic(model_id, dev, weights, lora); worst = 0.0
    for ctx, cands in (([], ["the", "i", "we", "my", "hello", "where", "could", "absolutely"]), (["i", "want"], ["to", "some", "water", "coffee", "a", "the", "go", "nothing", "something"]),
                       (["could", "you", "please", "tell", "me"], ["where", "what", "how", "the", "time", "it", "is", "about", "whether", "if", "i", "can"])):
        x, y = scores_naive(m, tk, bos, pad, dev, ctx, cands, case), scores_cached(m, tk, bos, pad, dev, ctx, cands, case); d = max(abs(p - q) for p, q in zip(x, y)); worst = max(worst, d)
        print(ctx, [round(v, 3) for v in x[:5]], "max |naive - cached|", f"{d:.2e}")
    print("SELFTEST", model_id, case, "PASS" if worst < 2e-3 else "FAIL", f"{worst:.2e}"); return worst < 2e-3
if __name__ == "__main__":
    import sys
    ok = selftest(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu", case=sys.argv[3] if len(sys.argv) > 3 else "lower"); sys.exit(0 if ok else 1)
