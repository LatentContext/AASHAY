"""Tests for the OPT-IN v3 modules (run: python test_v3_optin.py).  They use small general-text caps so they finish in about a minute; no GPU needed."""
import os, re, subprocess, sys
os.environ.setdefault("AAC_V3_GENERAL", "3000")
import predictor_v2, predictor_v3, unjumble_v3
PAT = {"en": r"^[a-z']+$", "hi": r"^[ऀ-ॣ०-ॿ]+$", "mr": r"^[ऀ-ॣ०-ॿ]+$", "gu": r"^[઀-૰૱-૿]+$"}

def test_predictor_v3_answers_in_all_languages_with_the_v2_contract():
    for lang in predictor_v2.LANGS:
        assert predictor_v3.available(lang), lang
        assert not predictor_v3.ready(lang) or True
        out = predictor_v3.predict([], lang, top_k=10, use_lm=False)
        assert predictor_v3.ready(lang), lang                                  # built on first use, ready afterwards
        assert len(out) == 10 and all({"word", "prob", "emoji", "order", "order_label", "source"} <= set(r) for r in out), lang
        assert all(re.match(PAT[lang], r["word"]) for r in out), (lang, [r["word"] for r in out])
        assert out[0]["source"].startswith("model-v3") and out[0]["order_label"] == "v3"

def test_prefix_filters_candidates_and_big_vocabulary_is_reachable():
    for lang, pre in (("en", "wa"), ("hi", "मु"), ("mr", "आ"), ("gu", "હુ")):
        out = predictor_v3.predict([], lang, prefix=pre, top_k=10, use_lm=False)
        assert out and all(r["word"].startswith(pre) for r in out), (lang, pre)
    big = predictor_v3.get_model("mr"); v2 = predictor_v2.get_model("mr")
    assert len(big.words) > 5 * len(v2.uni)                                    # the enlarged vocabulary is really in the pool

def test_context_changes_the_ranking():
    a = [r["word"] for r in predictor_v3.predict(["i"], "en", top_k=5, use_lm=False)]
    b = [r["word"] for r in predictor_v3.predict(["thank"], "en", top_k=5, use_lm=False)]
    assert a != b and "you" in b

def test_missing_corpora_falls_back_without_error():
    env = dict(os.environ, AAC_AASHAY_DIR="/nonexistent")
    code = "import predictor_v3 as P; assert P.predict([], 'en', use_lm=False) == [] and not P.available('en'); print('ok')"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-500:]

def test_unjumble_v3_count_engine_returns_a_permutation_and_keeps_chips_whole():
    unjumble_v3._get_count("en")
    r = unjumble_v3.suggest(["water", "want", "i"], "en")
    assert r and r["engine"] == "v3-count" and sorted(r["order"] if r["status"] == "suggested" else range(3)) == [0, 1, 2]
    assert sorted(r["unjumbled"]) == sorted(["water", "want", "i"]) and r["sentence"] == " ".join(r["unjumbled"])
    chips = ["my mother", "is", "cooking", "dinner"]
    r = unjumble_v3.suggest(chips, "en")
    assert r and "my mother" in r["unjumbled"] and sorted(r["unjumbled"]) == sorted(chips)          # a multi-word chip is never split
    r = unjumble_v3.suggest(["i", "want", "water"], "en")                                           # already in order -> unchanged, original order echoed
    assert r["status"] in ("unchanged", "suggested") and sorted(r["unjumbled"]) == sorted(["i", "want", "water"])

def test_unjumble_v3_keeps_the_users_order_when_it_is_fluent_enough_and_the_guard_can_be_switched_off():
    unjumble_v3._get_count("en"); old = unjumble_v3.KEEP_DELTA
    try:
        unjumble_v3.KEEP_DELTA = -1                                            # guard off: the solver rearranges the chips
        r = unjumble_v3.suggest(["water", "want", "i"], "en")
        assert "guard" not in r and r["status"] == "suggested" and sorted(r["unjumbled"]) == ["i", "want", "water"]
        unjumble_v3.KEEP_DELTA = 1e9                                           # any input counts as fluent enough: the user's own order is always kept
        r = unjumble_v3.suggest(["water", "want", "i"], "en")
        assert r["status"] == "unchanged" and r["unjumbled"] == ["water", "want", "i"] and r["order"] == [0, 1, 2] and r.get("guard") == "kept-your-order"
        assert r["alternatives"] and sorted(r["alternatives"][0].split()) == ["i", "want", "water"]      # the solver's own answer is still offered
    finally:
        unjumble_v3.KEEP_DELTA = old

def test_unjumble_v3_reranks_the_neural_nbest_with_the_ngram_model_and_can_be_switched_off():
    class Stub:                                                                # stands in for jumble/neural.py (no GPU here): units are single words
        @staticmethod
        def decompose(text, units):
            words, left, order = text.split(), list(range(len(units))), []
            for w in words:
                k = next((i for i in left if units[i] == w), None)
                if k is None: return None
                left.remove(k); order.append(k)
            return order if not left else None
    unjumble_v3._get_count("en"); old_mod, old_w = unjumble_v3._neural.get("mod"), dict(unjumble_v3.NG_WEIGHT); unjumble_v3._neural["mod"] = Stub
    try:
        units = ["water", "want", "i"]; cands = [("water want i", -0.1), ("i want water", -1.5), ("not a permutation", -0.01)]
        unjumble_v3.NG_WEIGHT["en"] = 0.0
        r = unjumble_v3._rerank("en", units, cands)
        assert [" ".join(units[i] for i in o) for o, _ in r] == ["water want i", "i want water"]               # neural order kept, the non-permutation dropped
        unjumble_v3.NG_WEIGHT["en"] = 0.75
        r = unjumble_v3._rerank("en", units, cands)
        assert " ".join(units[i] for i in r[0][0]) == "i want water" and r[0][1] > r[1][1]                       # the n-gram model overturns a 1.4-nat neural preference for word salad
    finally:
        unjumble_v3._neural["mod"] = old_mod; unjumble_v3.NG_WEIGHT.update(old_w)

def test_unjumble_v3_returns_none_where_the_legacy_path_must_answer():
    assert unjumble_v3.suggest(["one"], "en") is None                          # needs >= 2 chips
    assert unjumble_v3.suggest(["a"] * 30, "en") is None                       # too long (legacy reports "too_long")
    assert unjumble_v3.suggest(["i", " "], "en") is None                       # empty chip
    assert unjumble_v3.suggest(["3", "4"], "en") is None                       # no letters the model knows
    assert unjumble_v3.suggest(["a", "b"], "xx") is None                       # unsupported language
    unjumble_v3._count.pop("hi", None); unjumble_v3._count_failed["hi"] = "x"  # engine unavailable -> None (no neural engine here either)
    unjumble_v3._neural["solver"] = None
    assert unjumble_v3.suggest(["पानी", "चाहिए", "मुझे"], "hi") is None
    unjumble_v3._count_failed.pop("hi")

def test_unjumble_v3_adapter_map_gives_one_adapter_per_language_and_a_language_without_one_uses_the_cpu_engine():
    import json, tempfile
    d = tempfile.mkdtemp(); p = os.path.join(d, "jumble_map.json")
    json.dump({"_note": "x", "_sha256": {"a.pt": "00"}, "en": "a.pt", "hi": "b.pt", "mr": os.path.join(d, "sub", "c.pt")}, open(p, "w"))
    old = unjumble_v3.ADAPTER
    try:
        unjumble_v3.ADAPTER = p
        adapter, files = unjumble_v3._adapter_files()
        assert adapter == {"en": os.path.join(d, "a.pt"), "hi": os.path.join(d, "b.pt"), "mr": os.path.join(d, "sub", "c.pt")}     # relative names resolve against the json, "_" keys are notes
        assert files == list(adapter.values())
        unjumble_v3.ADAPTER = os.path.join(d, "single.pt")
        assert unjumble_v3._adapter_files() == (os.path.join(d, "single.pt"), [os.path.join(d, "single.pt")])                     # one file for every language, as before
    finally:
        unjumble_v3.ADAPTER = old
    class Solo:                                                                # a solver that only has an English adapter
        @staticmethod
        def covers(lang): return lang == "en"
        @staticmethod
        def solve_batch(*a, **k): raise AssertionError("must not be called for a language without an adapter")
    old_s = unjumble_v3._neural["solver"]; unjumble_v3._neural["solver"] = Solo
    try:
        assert unjumble_v3._solve_neural("hi", ["पानी", "चाहिए", "मुझे"]) is None
    finally:
        unjumble_v3._neural["solver"] = old_s

def test_defaults_are_unchanged_when_the_switches_are_unset():
    code = ("import os; [os.environ.pop(k, None) for k in ('AAC_LM_ADAPTERS','AAC_PREDICTOR','AAC_UNJUMBLE')];"
            "import lm_rerank as L, os; assert L.ADAPTERS == L.ADAPTERS_DEFAULT == os.path.join(L.HERE, 'lm_adapters'); print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-500:]
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py"), encoding="utf-8").read()
    assert 'os.environ.get("AAC_PREDICTOR", "v2") == "v3"' in src and 'os.environ.get("AAC_UNJUMBLE", "legacy") == "v3"' in src   # opt-in only

if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try: fn(); print("ok  ", name)
            except Exception as e: fails += 1; print("FAIL", name, repr(e)[:300])
    sys.exit(1 if fails else 0)
