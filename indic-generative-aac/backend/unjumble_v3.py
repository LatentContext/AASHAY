"""
unjumble_v3.py - OPT-IN word-order solver for the Sentence Canvas chips (AAC_UNJUMBLE=v3).  The default stays word_order.suggest_word_order (rules -> LLM -> HMM).

Engines, in order (the first that is ready and succeeds answers):
  1. neural   - BLOOM-560m + the jumble LoRA adapter with CONSTRAINED beam search: the output can only be a permutation of the chips, so nothing is added,
                dropped or repeated and a multi-word chip ("my mother") stays whole.  Needs CUDA and the adapter file(s): AAC_UNJUMBLE_ADAPTER is one .pt (all languages) or a .json map
                language -> .pt (one adapter per language, e.g. {"en": "jumble_run1.pt", "hi": "jumble_run2.pt", ...}; names relative to the .json); default lm_adapters_v3/jumble_map.json if it
                exists, else lm_adapters_v3/jumble.pt.  A language without an adapter is answered by the CPU engine.
  2. count    - CPU n-gram beam search over chips with the interpolated suffix model (no GPU; this is also the model for the phone).
  3. None     - the caller keeps the legacy path (word_order.suggest_word_order) and its status codes.
Nothing here blocks a request on a model build: engines load in a background thread (warm_up) and are skipped until ready.  Every exception -> None.
Environment: AAC_AASHAY_DIR, AAC_UNJUMBLE_ADAPTER, AAC_UNJUMBLE_BEAM (default 8), AAC_UNJUMBLE_DTYPE (fp16 | fp32, default fp16), AAC_V3_GENERAL (cap on general lines, default 100000), AAC_V3_MT=0 (leave the translated text out of the CPU model),
AAC_UNJUMBLE_NBEST (default 4) and AAC_UNJUMBLE_NG_WEIGHT (re-rank the neural n-best with the n-gram model; test: +3 to +7 exact match, 0 = off),
AAC_UNJUMBLE_COUNT_BEAM (CPU engine beam width, default 32), AAC_UNJUMBLE_KEEP_DELTA (default 1.0; keep the user's own order when the n-gram model finds it at most this many nats
less fluent than the solver's answer, so a sentence that is already fine is not rearranged; -1 turns this off).
"""
import importlib.util
import json
import os
import random
import sys
import threading
import time

import predictor_v2

HERE = os.path.dirname(os.path.abspath(__file__))
AASHAY = os.environ.get("AAC_AASHAY_DIR") or os.path.abspath(os.path.join(HERE, "..", "..", "aashay"))
_V3DIR = os.path.join(HERE, "lm_adapters_v3")
# one adapter file for every language (jumble.pt) or a map {"en": "run1.pt", "hi": "run2.pt", ...} in jumble_map.json (file names relative to the json): one adapter per language, loaded side by side
ADAPTER = os.environ.get("AAC_UNJUMBLE_ADAPTER") or (os.path.join(_V3DIR, "jumble_map.json") if os.path.exists(os.path.join(_V3DIR, "jumble_map.json")) else os.path.join(_V3DIR, "jumble.pt"))
BEAM = int(os.environ.get("AAC_UNJUMBLE_BEAM", "8"))
GENERAL_CAP = int(os.environ.get("AAC_V3_GENERAL", "100000"))
COUNT_BEAM = int(os.environ.get("AAC_UNJUMBLE_COUNT_BEAM", "32"))      # dev: +4 to +6 exact match over width 8 for hi/mr/gu; width 64 adds only 0.6 more at twice the time
NBEST = int(os.environ.get("AAC_UNJUMBLE_NBEST", "4"))                    # neural candidates that are re-scored with the n-gram model
# weight of the n-gram log-probability when the neural n-best is re-ranked: tuned on dev for the adapters actually loaded (English: first jumble run, Hindi/Marathi/Gujarati: second run), see
# aashay/results/jumble_combined_mix_beam8.json; AAC_UNJUMBLE_NG_WEIGHT overrides (one value for all languages), 0 turns re-ranking off
NG_WEIGHT = {"en": 0.75, "hi": 0.5, "mr": 0.3, "gu": 0.5}
if os.environ.get("AAC_UNJUMBLE_NG_WEIGHT"):
    NG_WEIGHT = {k: float(os.environ["AAC_UNJUMBLE_NG_WEIGHT"]) for k in NG_WEIGHT}
KEEP_DELTA = float(os.environ.get("AAC_UNJUMBLE_KEEP_DELTA", "1.0"))      # dev, expected exact match under an assumed 70/15/15 mix of shuffled / ordered / nearly ordered input: neural + n-gram (per-language mix) best at 0.0 (59.25; 1.0 gives 58.96, results/identity_guard_mix.json), CPU engine alone best at 2; 1.0 is the compromise (within 0.3 points of both optima, leaves ordered sentences alone more often)
MAX_CHIPS = 24
LANGS = predictor_v2.LANGS

_count, _count_failed, _lock = {}, {}, threading.Lock()
_neural = {"solver": None, "failed": None, "loading": False}
_gpu_lock = threading.Lock()
_mods = {}


def _aashay():
    if AASHAY not in sys.path:
        sys.path.insert(0, AASHAY)
    if "aashay_lm" not in _mods:
        from aashay_lm import suffix, jumble
        _mods["aashay_lm"] = (suffix, jumble)
    return _mods["aashay_lm"]


def _lines(lang, name):
    p = os.path.join(AASHAY, "data", "corpora", lang, name + ".txt")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def _build_count(lang):
    suffix, jumble = _aashay()
    sents = list(predictor_v2.load_sentences(lang)) + _lines(lang, "conversational") + ([] if os.environ.get("AAC_V3_MT", "1") == "0" else _lines(lang, "aac_mt"))   # translated text: +4 to +8 exact match for hi/mr/gu on dev
    gen = _lines(lang, "general"); random.Random(5).shuffle(gen); sents += gen[:GENERAL_CAP]
    sents = [" ".join(predictor_v2.words_of(s, lang)).split() for s in sents]
    ix = suffix.SuffixIndex([s for s in sents if s], max_ctx=5)
    return ix, jumble.unit_logp_interp(ix, cap=5, D=0.95)


def _adapter_files():
    """-> (what Solver() takes, [every file that must exist]).  AAC_UNJUMBLE_ADAPTER is either one .pt file or a .json map language -> file (names relative to the .json file)."""
    if ADAPTER.lower().endswith(".json"):
        base = os.path.dirname(os.path.abspath(ADAPTER))
        with open(ADAPTER, encoding="utf-8") as fh:
            m = json.load(fh)
        files = {lang: (f if os.path.isabs(f) else os.path.join(base, f)) for lang, f in m.items() if not lang.startswith("_")}
        return files, list(files.values())
    return ADAPTER, [ADAPTER]


def _load_neural():
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        adapter, files = _adapter_files()
        missing = [f for f in files if not os.path.exists(f)]
        if missing or not files:
            raise RuntimeError("no jumble adapter at " + (", ".join(missing) or ADAPTER))
        spec = importlib.util.spec_from_file_location("aashay_jumble_neural", os.path.join(AASHAY, "jumble", "neural.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _neural["mod"] = mod
        _neural["solver"] = mod.Solver(adapter, device="cuda", dtype=os.environ.get("AAC_UNJUMBLE_DTYPE", "fp16"))
    except Exception as e:
        _neural["failed"] = repr(e)[:200]
        print("[unjumble_v3] neural engine unavailable:", _neural["failed"])
    finally:
        _neural["loading"] = False


def warm_up(langs=LANGS):
    """background: try the neural engine, build the CPU engine for every language (a few seconds to a minute each)"""
    if _neural["solver"] is None and not _neural["failed"] and not _neural["loading"]:
        _neural["loading"] = True
        _load_neural()
    for lang in langs:
        _get_count(lang)


def _get_count(lang):
    if lang in _count:
        return _count[lang]
    if lang in _count_failed or lang not in LANGS:
        return None
    with _lock:
        if lang in _count:
            return _count[lang]
        try:
            _count[lang] = _build_count(lang)
        except Exception as e:
            _count_failed[lang] = repr(e)[:200]
            print("[unjumble_v3] count engine unavailable for", lang, _count_failed[lang])
            return None
    return _count[lang]


def _units(words, lang):
    """normalised chip labels (the form the models were trained on); None if any chip has no usable letters"""
    units = [" ".join(predictor_v2.words_of(w, lang)) for w in words]
    return units if all(units) and not any(" / " in u for u in units) else None


def _rerank(lang, units, cands):
    """cands: [(text, neural_logprob)] -> [(order, combined_score)] best first, where combined = neural + weight * n-gram log-probability (the n-gram engine must be ready; otherwise the neural order is kept).
    Candidates that are not a permutation of the chips are dropped."""
    mod = _neural["mod"]; c = _count.get(lang); w = NG_WEIGHT.get(lang, 0.0) if c is not None else 0.0; scored = []
    jumble = _aashay()[1] if w else None
    for text, lp in cands:
        order = mod.decompose(text, units) if text else None
        if order is None:
            continue
        ng = jumble.score_order(c[1], tuple(units[i] for i in order)) if w else 0.0
        scored.append((order, float(lp) + w * ng))
    if w:
        scored.sort(key=lambda x: -x[1])
    return scored


def _solve_neural(lang, units):
    s = _neural["solver"]
    if s is None or not s.covers(lang):                    # no adapter for this language: the CPU engine answers
        return None
    with _gpu_lock:
        out = s.solve_batch([(lang, units)], beam=BEAM, nret=min(max(NBEST, 3), BEAM))[0]       # n-best: re-ranked below, the best and up to two other valid orders are returned
    if not out:
        return None
    ranked = _rerank(lang, units, out)
    if not ranked:
        return None
    order, score = ranked[0]
    alts = []
    for o, _ in ranked[1:]:
        t = " ".join(units[i] for i in o)
        if o != order and t not in alts:
            alts.append(t)
    return order, float(score), "v3-neural", alts[:2]


def _solve_count(lang, units):
    c = _count.get(lang)
    if c is None:
        return None
    _, jumble = _aashay()
    ix, lp = c
    best = jumble.beam(lp, list(units), COUNT_BEAM, ctx=5)            # tuple of units, a permutation of the input (ctx=5: the model looks at 5 words, so equal futures are merged)
    from collections import defaultdict, deque
    pos = defaultdict(deque)
    for i, u in enumerate(units):
        pos[u].append(i)
    order = [pos[u].popleft() for u in best]
    return order, float(jumble.score_order(lp, best)), "v3-count", []


def suggest(words, language):
    """-> response dict (same fields as word_order.suggest_word_order plus "engine") or None (caller falls back to the legacy path)."""
    if language not in LANGS or not (2 <= len(words) <= MAX_CHIPS) or any(not w.strip() or len(w) > 120 for w in words):
        return None
    units = _units(words, language)
    if units is None:
        return None
    res = None
    for engine in (_solve_neural, _solve_count):
        try:
            res = engine(language, units)
        except Exception as e:
            print("[unjumble_v3]", engine.__name__, "failed:", repr(e)[:160])
            res = None
        if res is not None and sorted(res[0]) == list(range(len(words))):      # must be a permutation of the chips, whatever the engine says
            break
        res = None
    if res is None:
        return None
    order, score, engine, alts = res
    original = list(range(len(words)))
    guard = None
    if KEEP_DELTA >= 0 and order != original and _count.get(language) is not None:       # keep a sentence that is already fine (dev: 50% -> 79% of already-ordered inputs left alone)
        try:
            _, jumble = _aashay()
            lp = _count[language][1]
            if jumble.score_order(lp, tuple(units)) >= jumble.score_order(lp, tuple(units[i] for i in order)) - KEEP_DELTA:
                alts = [" ".join(units[i] for i in order)] + list(alts)                   # the solver's own answer stays available as an alternative
                order, guard = original, "kept-your-order"
        except Exception as e:
            print("[unjumble_v3] keep-order check failed:", repr(e)[:160])
    ordered = [words[i] for i in order]
    status = "suggested" if order != original else "unchanged"
    out = {"status": status, "jumbled": list(words), "unjumbled": ordered, "order": order if status == "suggested" else original,
           "score": round(score, 3), "sentence": " ".join(ordered), "engine": engine}
    if alts:                                                       # extra field, ignored by clients that do not know it
        out["alternatives"] = alts
    if guard:
        out["guard"] = guard
    return out


def status():
    return {"neural_ready": _neural["solver"] is not None, "neural_failed": _neural["failed"], "count_ready": sorted(_count), "count_failed": dict(_count_failed),
            "adapter": ADAPTER, "beam": BEAM, "count_beam": COUNT_BEAM, "keep_delta": KEEP_DELTA, "ng_weight": NG_WEIGHT, "nbest": NBEST, "aashay_dir": AASHAY}
