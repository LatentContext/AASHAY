"""Model bundle loader: a directory with  index/<lang>.idx  (saved n-gram index) and  data/<lang>/aac_train.txt  (in-domain sentences), as written by
aashay/phone/build_bundle.py.  Pure Python; no GPU, no third-party packages.  The same bundle runs on a PC and in Termux on a phone."""
import math, os
from . import jumble, suffix, v3

class Bundle:
    def __init__(self, path):
        self.path = os.path.abspath(path); self._v3, self._lp = {}, {}
        if not os.path.isdir(os.path.join(self.path, "index")): raise FileNotFoundError(f"{self.path} has no index/ directory (build one with aashay/phone/build_bundle.py)")

    def languages(self):
        return sorted(f[:-4] for f in os.listdir(os.path.join(self.path, "index")) if f.endswith(".idx"))

    def _model(self, lang):
        if lang not in self._v3:
            if lang not in self.languages(): raise KeyError(f"language {lang!r} not in this bundle (has {self.languages()})")
            G = suffix.SuffixIndex.load(os.path.join(self.path, "index", f"{lang}.idx"))
            with open(os.path.join(self.path, "data", lang, "aac_train.txt"), encoding="utf-8") as f: aac = [l.strip() for l in f if l.strip()]
            self._v3[lang] = v3.V3(lang, aac, G=G); self._lp[lang] = jumble.unit_logp_interp(G, cap=5, D=0.95)
        return self._v3[lang]

    def predict(self, lang, context_words, prefix="", top=5):
        """-> up to `top` words, best first: the next word, or the completion of the typed `prefix`"""
        return self._model(lang).predictor()(list(context_words), prefix, top)

    def unjumble(self, lang, chips, beam=32, keep_delta=1.0):
        """chips: labels (a chip may be several words).  -> {"order": [indices into chips], "chips": reordered labels, "sentence": str, "logprob": float}
        beam=32 (dev: +4 to +6 exact match over 8 for hi/mr/gu, 64 adds 0.6 more at twice the time).  keep_delta: the user's own order is returned unchanged when the n-gram model finds it at most this
        many nats less fluent than the best order found (so a sentence that is already fine is not rearranged; the best order is then given as "solver_sentence"); negative turns this off."""
        m = self._model(lang); P2 = v3.P2; lp = self._lp[lang]
        units = [" ".join(P2.words_of(c, lang)) for c in chips]
        if not chips or not all(units): raise ValueError("every chip needs at least one letter of the language's script")
        best = jumble.beam(lp, list(units), beam, ctx=5); res = {}
        if keep_delta >= 0 and tuple(best) != tuple(units) and jumble.score_order(lp, tuple(units)) >= jumble.score_order(lp, tuple(best)) - keep_delta:
            res["solver_sentence"] = " ".join(chips[i] for i in self._positions(units, best)); res["kept_your_order"] = True; best = tuple(units)
        order = self._positions(units, best)
        res.update({"order": order, "chips": [chips[i] for i in order], "sentence": " ".join(chips[i] for i in order), "logprob": round(jumble.score_order(lp, tuple(best)), 3)})
        return res

    @staticmethod
    def _positions(units, best):
        pos = {}
        for i, u in enumerate(units): pos.setdefault(u, []).append(i)
        return [pos[u].pop(0) for u in best]

    def ksr(self, lang, messages, k=5):
        """KSR@5 (grapheme units) of the shortlist predictor on `messages`; returns (ksr_percent, literal_actions, prediction_actions)"""
        from . import ksr as K
        pred = self._model(lang).predictor(); lit = cost = 0
        for msg in messages:
            l, c = K.replay(msg, pred, k); lit += l; cost += c
        return (100.0 * (lit - cost) / lit if lit else float("nan")), lit, cost
