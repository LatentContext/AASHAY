"""The extra vocabulary (frontend/vocabulary-extra.js): generated from its table, every word tied to a symbol file of the BCI Authorized Vocabulary by its BCI-AV number
(W3C AAC Registry), labels unique per language (the sentence strip finds a chip's symbol by label), keys never clash with the base board."""
import collections, csv, importlib.util, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
FE = os.path.join(ROOT, "indic-generative-aac", "frontend")
spec = importlib.util.spec_from_file_location("make_vocabulary_extra", os.path.join(HERE, "..", "tools", "make_vocabulary_extra.py")); mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
ROWS = list(csv.DictReader(open(mk.TSV, encoding="utf-8"), delimiter="\t"))


def test_files_match_the_table():
    js, ids, n = mk.build()
    assert open(os.path.join(FE, "vocabulary-extra.js"), encoding="utf-8").read() == js and n == len(ROWS) >= 300
    assert json.load(open(os.path.join(FE, "bliss", "bliss-index.json"), encoding="utf-8"))["ids"] == ids


def test_every_word_has_a_symbol_file_and_all_four_labels():
    for r in ROWS:
        assert os.path.exists(os.path.join(FE, "bliss", "svg", r["bliss_file"])), r["key"]
        assert r["key"].startswith("X_") and r["bciav"].isdigit() and r["registry_glosses"], r["key"]
        assert all(r[l].strip() for l in ("en", "hi", "mr", "gu")), r["key"]


def test_labels_are_unique_per_language_and_do_not_reuse_base_board_labels():
    html = open(os.path.join(FE, "index.html"), encoding="utf-8").read()
    start = html.index("const SYMBOL_DATABASE = {"); block = html[start:html.index("function visualItem", start)]
    base = collections.defaultdict(set)
    for m in re.finditer(r"labels:\s*\{\s*en:\s*'([^']*)',\s*hi:\s*'([^']*)',\s*gu:\s*'([^']*)',\s*mr:\s*'([^']*)'", block):
        for lang, value in zip(("en", "hi", "gu", "mr"), m.groups()): base[lang].add(value.lower())
    seen = {lang: {} for lang in ("en", "hi", "gu", "mr")}
    for r in ROWS:
        for lang in seen:
            v = r[lang].lower()
            assert v not in base[lang], (r["key"], lang, v)
            assert v not in seen[lang], (r["key"], lang, v, seen[lang][v])
            seen[lang][v] = r["key"]
    assert len({r["key"] for r in ROWS}) == len(ROWS)
