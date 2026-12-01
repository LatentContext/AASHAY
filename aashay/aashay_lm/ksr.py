"""KSR@5 = 100 * (sum literal actions - sum prediction-path actions) / sum literal actions  (plan, note 18).
Perfect operator, no rejection memory, no selection overhead.  Spaces and punctuation count as units.
predictor(context_words, prefix, k) -> list of candidate words (best first); at most k unique are used."""
from .text import units

def replay(text, predictor, k=5, unit="grapheme", trace=None):
    """Returns (literal_actions, prediction_actions) for one reference string. Words are split on single spaces."""
    words = text.split(" ")
    literal = len(units(text, unit))
    cost, ctx = 0, []
    for wi, w in enumerate(words):
        wu = units(w, unit)
        last = wi == len(words) - 1
        typed, done = 0, False
        while typed < len(wu):                       # a suggestion shown after `typed` units; completing at len(wu) is just typing the space
            prefix = "".join(wu[:typed])
            seen, cands = set(), []
            for c in predictor(list(ctx), prefix, k):
                if c not in seen: seen.add(c); cands.append(c)
                if len(cands) == k: break
            if w in cands:
                cost += 1                            # one action; remainder and the following space are supplied
                if trace is not None: trace.append({"word": w, "typed": typed, "rank": cands.index(w) + 1, "action": "select"})
                done = True; break
            cost += 1                                # type the next unit
            typed += 1
        if not done:
            if trace is not None: trace.append({"word": w, "typed": len(wu), "rank": None, "action": "literal"})
            if not last: cost += 1                   # type the space
        ctx.append(w)
    return literal, cost

def ksr(texts, predictor, k=5, unit="grapheme"):
    lit = pred = 0
    for t in texts:
        l, p = replay(t, predictor, k, unit); lit += l; pred += p
    return {"ksr": 100.0 * (lit - pred) / lit if lit else float("nan"), "literal": lit, "prediction": pred, "items": len(texts)}
