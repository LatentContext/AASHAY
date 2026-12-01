"""Neural jumble solver with CONSTRAINED beam search (Phase J.3 + J.4).  BLOOM-560m + LoRA (run-1/run-2 adapters), all four languages.
Every generated token sequence must spell a permutation of the input units, so
  * the output multiset always equals the input (violations are impossible, not just filtered),
  * a multi-word unit ("my mother", "this Sunday") can only appear whole and in one piece,
  * the scores are the model's true log-probabilities (the constraint masks tokens after the softmax, it does not renormalise).
Mechanism: HF generate(num_beams=B, prefix_allowed_tokens_fn=...), where the function tracks the set of parse states
(units still unused, unit being spelled) of the tokens generated so far; ambiguity (two units share a first token, or one unit is a prefix of another)
is handled by keeping all consistent states.  Usage:
    S = Solver(adapter="ckpt/jumble_v2/best_em.pt", device="cuda"); S.solve_batch([("hi", ["फोन", "यूसुफ", "से", "किया"])], beam=8) -> [[(text, logprob), ...]]
One adapter per language is supported too:  Solver(adapter={"en": "ckpt/jumble_v2/adapter_final.pt", "hi": "ckpt/jumble_v3/adapter_final.pt", ...}); a plain path still serves every language."""
import os, sys, time, torch
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
from transformers import AutoTokenizer, AutoModelForCausalLM
from lora import add_lora

def prompt(lang, units): return f"{lang}\nJumbled: {' / '.join(units)}\nCorrect:"

def decompose(text, units):
    """order of `units` (indices, each used once; identical units are interchangeable, left to right) whose words concatenate to `text`, or None"""
    words = text.split(); U = [u.split() for u in units]; used = [False] * len(U); out = []
    def rec(pos):
        if pos == len(words): return all(used)
        seen = set()
        for i, u in enumerate(U):
            if used[i] or tuple(u) in seen: continue
            seen.add(tuple(u))
            if u and words[pos:pos + len(u)] == u:
                used[i] = True; out.append(i)
                if rec(pos + len(u)): return True
                used[i] = False; out.pop()
        return False
    return list(out) if rec(0) else None

class Constraint:
    """token-level automaton for ONE item: spell a permutation of `units` (list of strings), then EOS."""
    def __init__(self, tok_seqs, eos):
        self.eos = eos; ids = {}; self.seqs = []; counts = []
        for s in tok_seqs:
            s = tuple(s)
            if s not in ids: ids[s] = len(self.seqs); self.seqs.append(s); counts.append(0)
            counts[ids[s]] += 1
        self.start = (tuple(counts), None); self.cache = {(): frozenset([self.start])}; self.total = sum(len(s) * c for s, c in zip(self.seqs, counts)) + 1
    def _step(self, states, t):
        out = set()
        for rem, cur in states:
            if cur is not None:
                u, k = cur
                if self.seqs[u][k] == t: out.add((rem, None if k + 1 == len(self.seqs[u]) else (u, k + 1)))
            else:
                for u, c in enumerate(rem):
                    if c and self.seqs[u][0] == t:
                        r = list(rem); r[u] -= 1; out.add((tuple(r), None if len(self.seqs[u]) == 1 else (u, 1)))
        return frozenset(out)
    def states(self, gen):
        gen = tuple(gen); st = self.cache.get(gen)
        if st is None:
            st = self._step(self.states(gen[:-1]), gen[-1]); self.cache[gen] = st
        return st
    def allowed(self, gen):
        st = self.states(gen); a = set()
        for rem, cur in st:
            if cur is not None: a.add(self.seqs[cur[0]][cur[1]])
            elif not any(rem): a.add(self.eos)
            else: a.update(self.seqs[u][0] for u, c in enumerate(rem) if c)
        return sorted(a) or [self.eos]

class _LastTokenHead(torch.nn.Module):
    """generate() builds [batch x length x 250k] logits at prefill; only the last position is ever used, so compute just that"""
    def __init__(self, head): super().__init__(); self.head = head
    def forward(self, h): return self.head(h[:, -1:, :])

class Solver:
    def __init__(self, adapter, model="bigscience/bloom-560m", device="cuda", rank=None, dtype="fp32"):
        """adapter: a path (one LoRA adapter for every language, as before) or {lang: path} (one adapter per language, e.g. the first jumble run for English and the second run for Hindi, Marathi and
        Gujarati; "*" is the fallback for any other language; all must have the same rank).  The weights of every adapter stay on the CPU and are copied into the model when the language of a call
        needs another one (a few milliseconds).  Not thread-safe: the caller serialises calls (the app holds a GPU lock)."""
        self.tok = AutoTokenizer.from_pretrained(model); self.eos = self.tok.eos_token_id; self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.dev = torch.device(device); m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16 if dtype == "fp16" else torch.float32).to(self.dev); m.requires_grad_(False)
        self._paths = dict(adapter) if isinstance(adapter, dict) else {"*": adapter}; self._sd = {}; steps = {}
        for p in dict.fromkeys(self._paths.values()):
            s = torch.load(p, map_location="cpu"); lo = s["lora"] if "lora" in s else s
            self._sd[p] = {k: v.float() for k, v in lo.items()}; steps[p] = s.get("step") if isinstance(s, dict) else None
        first = next(iter(self._sd)); rk = {p: next(v.shape[1] for k, v in sd.items() if k.endswith(".A")) for p, sd in self._sd.items()}
        assert len(set(rk.values())) == 1, f"adapters have different ranks: {rk}"
        r = rank or rk[first]; add_lora(m, r, 2 * r); self.m = m; self._active = None; self._use(first)
        m.lm_head = _LastTokenHead(m.lm_head); self.m = m.eval(); self.rank = r; self.info = {"adapter": adapter, "rank": r, "step": steps[first] if len(self._sd) == 1 else steps}
    def covers(self, lang): return lang in self._paths or "*" in self._paths
    def _path_for(self, lang):
        p = self._paths.get(lang) or self._paths.get("*")
        if p is None: raise KeyError(f"no jumble adapter for language {lang!r} (have {sorted(self._paths)})")
        return p
    def _use(self, path):
        if path == self._active: return
        miss = self.m.load_state_dict(self._sd[path], strict=False); assert not [k for k in miss.unexpected_keys], miss.unexpected_keys
        self._active = path
    def unit_tokens(self, u): return self.tok(" " + u, add_special_tokens=False)["input_ids"]
    def solve_batch(self, items, beam=8, nret=None):
        """items: [(lang, [unit strings in jumbled order]), ...] -> per item a list of (sentence, logprob), best first (all valid by construction).  Items are grouped by the adapter their language uses."""
        groups = {}
        for j, (lang, _) in enumerate(items): groups.setdefault(self._path_for(lang), []).append(j)
        if len(groups) <= 1:
            for p in groups: self._use(p)
            return self._solve_batch(items, beam, nret)
        res = [None] * len(items)
        for p, idx in groups.items():
            self._use(p)
            for j, r in zip(idx, self._solve_batch([items[j] for j in idx], beam, nret)): res[j] = r
        return res
    @torch.no_grad()
    def _solve_batch(self, items, beam=8, nret=None):
        nret = nret or beam; cons = [Constraint([self.unit_tokens(u) for u in units], self.eos) for _, units in items]
        P = [self.tok(prompt(lang, units))["input_ids"] for lang, units in items]; B = len(P); L = max(map(len, P))
        ids = torch.full((B, L), self.pad, dtype=torch.long); att = torch.zeros((B, L), dtype=torch.long)
        for j, p in enumerate(P): ids[j, L - len(p):] = torch.tensor(p); att[j, L - len(p):] = 1
        def allowed(b, sent): return cons[b].allowed(sent[L:].tolist())
        out = self.m.generate(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev), num_beams=beam, num_return_sequences=nret, max_new_tokens=max(c.total for c in cons) + 1,
                              do_sample=False, early_stopping=True, length_penalty=0.0, prefix_allowed_tokens_fn=allowed, eos_token_id=self.eos, pad_token_id=self.pad,
                              output_scores=True, return_dict_in_generate=True)
        seq = out.sequences[:, L:]; sc = out.sequences_scores.tolist(); res = []
        for b in range(B):
            r = []
            for k in range(nret):
                row = seq[b * nret + k].tolist(); row = row[:row.index(self.eos)] if self.eos in row else row
                r.append((self.tok.decode(row, skip_special_tokens=True).strip(), sc[b * nret + k]))
            res.append(r)
        return res
    def solve(self, lang, units, beam=8): return self.solve_batch([(lang, units)], beam)[0]
    @torch.no_grad()
    def score_orders(self, lang, units, orders, batch=24):
        """the model's log-probability of each candidate order of `units` (forced decoding): sum over the order's tokens plus the end token, not renormalised, i.e. exactly the score
        solve_batch reports for the sequences it finds.  orders: lists of unit strings (permutations of `units`) -> list of floats."""
        self._use(self._path_for(lang)); P = self.tok(prompt(lang, units))["input_ids"]; seqs = [[t for u in o for t in self.unit_tokens(u)] + [self.eos] for o in orders]; out = []; head = self.m.lm_head.head
        for s in range(0, len(seqs), batch):
            ch = seqs[s:s + batch]; T = max(map(len, ch)); L = len(P) + T
            ids = torch.full((len(ch), L), self.pad, dtype=torch.long); att = torch.zeros((len(ch), L), dtype=torch.long)
            for j, x in enumerate(ch): f = P + x; ids[j, :len(f)] = torch.tensor(f); att[j, :len(f)] = 1             # right padding: padded positions come after every real one
            h = self.m.transformer(input_ids=ids.to(self.dev), attention_mask=att.to(self.dev)).last_hidden_state[:, len(P) - 1:L - 1]
            lg = torch.log_softmax(head(h).float(), -1); tgt = ids[:, len(P):].to(self.dev); lp = lg.gather(2, tgt[:, :, None])[:, :, 0]
            mask = att[:, len(P):].to(self.dev).float(); out += (lp * mask).sum(1).tolist()
        return out
