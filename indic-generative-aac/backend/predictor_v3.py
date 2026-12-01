"""
predictor_v3.py - OPT-IN next-word / word-completion predictor (AAC_PREDICTOR=v3).  The default stays predictor_v2.

Same public API as predictor_v2.predict.  Differences (see aashay/aashay_lm/v3.py and aashay/results/BASELINE_FINDINGS.md):
  * the in-domain AAC model (predictor_v2's own) is combined with an interpolated suffix model over the enlarged conversational + general text
    (hierarchical back-off: AAC statistics where they have evidence, the large model where they have none);
  * the candidate pool uses the big vocabulary, so words never seen in AAC training can be suggested after a few letters;
  * measured on the frozen DEV messages with train-only builds (KSR@5, paired bootstrap vs predictor_v2): en +3.1, hi +0.9, mr +2.4, gu +1.5.
Any problem (corpora missing, build failure, exception) -> predict() returns [] and the caller falls back to predictor_v2, then the legacy engine.
Environment: AAC_V3_MT=0 leaves the translated text out; AAC_AASHAY_DIR (default <repo>/aashay), AAC_V3_GENERAL (cap on general-text lines per language, default 150000).
Further opt-in switches (plan V2, aashay/bloom_improve/PLAN_V2_PROGRESS.md; all unset = exactly the behaviour above):
  AAC_V3_SYNTH=<names>   text files data/corpora/<lang>/<name>.txt (comma separated; English: synth_all = 259k messages written by an OPT-350m AAC model) added to the in-domain and the enlarged text of the CPU stack
  AAC_RANKERS=<dir>      <dir>/<lang>.npz = learned re-ranker (2-layer network over the CPU score components and the language-model scores, aashay_lm/stack_predictor.py) instead of the fixed mixture
                         0.1 * CPU + 0.9 * LM.  Fallbacks: ranker error -> fixed mixture; language model unavailable -> CPU order; v3 unavailable -> v2 -> legacy.
"""
import os
import random
import sys
import threading

import predictor_v2

HERE = os.path.dirname(os.path.abspath(__file__))
AASHAY = os.environ.get("AAC_AASHAY_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "aashay"))
GENERAL_CAP = int(os.environ.get("AAC_V3_GENERAL", "150000"))
SYNTH = [n for n in os.environ.get("AAC_V3_SYNTH", "").split(",") if n.strip()]
RANKERS = os.environ.get("AAC_RANKERS", "")
LANGS = predictor_v2.LANGS

_models, _failed, _lock = {}, {}, threading.Lock()
_stack = {}                                                           # lang -> StackPredictor or None (learned ranker; AAC_RANKERS)
_v3 = None


def _lines(lang, name):
    p = os.path.join(AASHAY, "data", "corpora", lang, name + ".txt")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def available(lang):
    return lang in LANGS and predictor_v2.available(lang) and os.path.isdir(os.path.join(AASHAY, "data", "corpora", lang))


def get_model(lang):
    """Build lazily (about a minute per language); None when unavailable.  Callers must not block a request on a first build: use ready()."""
    global _v3
    if lang in _models:
        return _models[lang]
    if lang in _failed or not available(lang):
        return None
    with _lock:
        if lang in _models:
            return _models[lang]
        try:
            if _v3 is None:
                if AASHAY not in sys.path:
                    sys.path.insert(0, AASHAY)
                from aashay_lm import v3 as _mod
                _v3 = _mod
            aac = predictor_v2.load_sentences(lang)                       # the shipped AAC sentences (deployment uses all of them)
            gen = _lines(lang, "general"); random.Random(5).shuffle(gen)
            mt = [] if os.environ.get("AAC_V3_MT", "1") == "0" else _lines(lang, "aac_mt")        # machine-translated AAC-style text (hi, mr, gu); +0.9 KSR on average on dev (see aashay/results)
            xs = [x for n in SYNTH for x in _lines(lang, n)]                                       # opt-in synthetic text: in-domain (A) once, enlarged text (G) twice, as in aashay/bloom_improve/crossfit_build.py
            big = _lines(lang, "conversational") + gen[:GENERAL_CAP] + xs + aac + xs + mt
            if not big:
                raise RuntimeError("no enlarged corpus for " + lang)
            _models[lang] = _v3.V3(lang, aac + xs, big)
        except Exception as e:                                            # never take the app down; the caller falls back
            _failed[lang] = repr(e)[:200]
            print("[predictor_v3] unavailable for", lang, _failed[lang])
            return None
    return _models.get(lang)


def ready(lang):
    return lang in _models


def _stack_for(lang, m):
    """the learned ranker of this language (AAC_RANKERS=<dir>/<lang>.npz) wired to the GPU language model of lm_rerank, or None (then the fixed mixture is used)"""
    if not RANKERS:
        return None
    if lang in _stack:
        return _stack[lang]
    sp, path = None, os.path.join(RANKERS, lang + ".npz")
    if os.path.exists(path):
        try:
            if AASHAY not in sys.path:
                sys.path.insert(0, AASHAY)
            from aashay_lm import stack_predictor
            import lm_rerank
            sp = stack_predictor.StackPredictor(m, lambda ctx, words, _l=lang: lm_rerank.logp(_l, ctx, words), ranker_path=path)
        except Exception as e:                                        # a bad file never takes the predictor down
            print("[predictor_v3] ranker unavailable for", lang, repr(e)[:200])
    _stack[lang] = sp
    return sp


def predict(words, language, prefix="", top_k=10, emojis=None, use_lm=True, personal=None):
    """Same contract as predictor_v2.predict: list of {"word","prob","emoji","order","order_label","source"}; [] = caller falls back."""
    if language not in LANGS:
        return []
    m = get_model(language)
    if m is None:
        return []
    ctx = [w for t in words for w in predictor_v2.words_of(t, language)]
    pre = "".join(predictor_v2.words_of(prefix or "", language)) if prefix else ""
    full, src, stacked = None, "model-v3", False
    sp = _stack_for(language, m) if use_lm else None
    if sp is not None:                                                    # opt-in learned ranker: CPU shortlist -> LM scores -> ranker (it falls back to the fixed mixture / CPU order itself)
        try:
            ranked, how = sp.rank(words, prefix or "")
            if ranked:
                full, stacked = ranked, True
                src = {"stack": "model-v3+stack", "mixture": "model-v3+lm", "cpu": "model-v3"}[how]
        except Exception:
            full, stacked = None, False
    if full is None:
        full = m.rank(ctx, pre)
    if not full:
        return []
    if use_lm and not stacked:                                            # optional GPU re-ranking of the shortlist (lm_rerank.py), exactly as in v2
        try:
            import lm_rerank
            lm = lm_rerank.rerank(language, ctx, full)
            if lm is not None:
                full, src = lm, "model-v3+lm"
        except Exception:
            pass
    if personal is not None:
        full = predictor_v2.personalise(full, personal, ctx, pre, predictor_v2.LAM[language])
        src += "+personal" if personal.uni else ""
    ranked = full[:top_k]
    tot = sum(s for s, _ in ranked) or 1.0
    emojis = emojis or {}
    return [{"word": w, "prob": round(s / tot, 3), "emoji": emojis.get(w, "✨" if language != "en" else "💬"),
             "order": 0, "order_label": "v3", "source": src} for s, w in ranked]


def stats():
    return {"languages_ready": sorted(_models), "failed": dict(_failed), "general_cap": GENERAL_CAP, "aashay_dir": AASHAY, "synthetic_text": SYNTH, "rankers_dir": RANKERS or None,
            "rankers_loaded": sorted(l for l, sp in _stack.items() if sp is not None), "ranker_stats": {l: sp.stats for l, sp in _stack.items() if sp is not None}}
