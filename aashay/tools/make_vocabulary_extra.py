"""Rebuilds indic-generative-aac/frontend/vocabulary-extra.js and the registry map of bliss/bliss-index.json from aashay/tools/vocabulary-extra-source.tsv.

Each word of the table carries its BCI-AV number (the symbol identifier of the W3C AAC Registry, https://www.w3.org/TR/aac-registry/) and the symbol file it maps to.
Nothing is looked up on the network: the table already holds the numbers, the registry glosses they were matched on and the file names.
  python3 aashay/tools/make_vocabulary_extra.py            # writes the two files
  python3 aashay/tools/make_vocabulary_extra.py --check    # exits 1 when they differ from the table (used by the tests)
Hindi / Marathi / Gujarati labels were written by hand and cross-checked against NLLB-200 (600M); they still want a native-speaker review."""
import collections, csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
FE = os.path.join(ROOT, "indic-generative-aac", "frontend"); TSV = os.path.join(HERE, "vocabulary-extra-source.tsv")
# the seven new tabs: label in four languages, the tab's own symbol (BCI-AV number and file) and where it sits in the tab row
CATS = [
    dict(id="questions", b=16445, after="core", icon="❓", accent="card-accent-purple", label=dict(en="Questions", hi="प्रश्न", gu="પ્રશ્નો", mr="प्रश्न")),
    dict(id="describe", b=13661, after="actions", icon="📏", accent="card-accent-sky", label=dict(en="Describing", hi="वर्णन", gu="વર્ણન", mr="वर्णन")),
    dict(id="time", b=17732, after="body", icon="🕒", accent="card-accent-indigo", label=dict(en="Time", hi="समय", gu="સમય", mr="वेळ")),
    dict(id="things", b=17717, after="time", icon="🧰", accent="card-accent-amber", label=dict(en="Things", hi="चीज़ें", gu="વસ્તુઓ", mr="वस्तू")),
    dict(id="clothes", b=13366, after="things", icon="👕", accent="card-accent-pink", label=dict(en="Clothes", hi="कपड़े", gu="કપડાં", mr="कपडे")),
    dict(id="animals", b=12378, after="clothes", icon="🐾", accent="card-accent-emerald", label=dict(en="Animals & Nature", hi="जानवर व प्रकृति", gu="પ્રાણીઓ અને પ્રકૃતિ", mr="प्राणी व निसर्ग")),
    dict(id="numbers", b=15742, after="animals", icon="🔢", accent="card-accent-teal", label=dict(en="Numbers & Colours", hi="अंक व रंग", gu="અંક અને રંગ", mr="अंक व रंग")),
]
TAB_FILES = {16445: "question", 13661: "describe-to", 17732: "time", 17717: "thing", 13366: "clothing", 12378: "animal", 15742: "number"}   # symbol file (without .svg) of each tab


def build():
    rows = list(csv.DictReader(open(TSV, encoding="utf-8"), delimiter="\t"))
    words = collections.OrderedDict()
    for r in rows:
        words.setdefault(r["category"], []).append(dict(k=r["key"], e=r["emoji"], b=int(r["bciav"]), c=r["class"], l=dict(en=r["en"], hi=r["hi"], gu=r["gu"], mr=r["mr"])))
    js = ["/* AASHAY: " + str(len(rows)) + " more words, each tied to a Bliss symbol by its BCI-AV number (the identifier of the W3C AAC Registry, https://www.w3.org/TR/aac-registry/).",
          "   Merged into the board by index.html; k = word key (never sent to the backend as a concept id), e = emoji fallback, b = BCI-AV number, c = word type colour, l = labels.",
          "   Source table with the registry glosses: aashay/tools/vocabulary-extra-source.tsv. Hindi / Marathi / Gujarati labels are written by hand, cross-checked against NLLB, and want a native-speaker review. */",
          "window.AAC_VOCAB_EXTRA={categories:" + json.dumps(CATS, ensure_ascii=False) + ",", "words:{"]
    for cat, lst in words.items():
        js.append(" %s:[" % json.dumps(cat))
        js += ["  " + json.dumps(w, ensure_ascii=False, separators=(",", ":")) + "," for w in lst]
        js.append(" ],")
    js.append("}};")
    ids = {r["bciav"]: r["bliss_file"][:-4] for r in rows}
    ids.update({str(b): s for b, s in TAB_FILES.items()})
    return "\n".join(js) + "\n", {str(k): v for k, v in ids.items()}, len(rows)


def main():
    js, ids, n = build()
    index_path = os.path.join(FE, "bliss", "bliss-index.json"); index = json.load(open(index_path, encoding="utf-8"))
    index["ids"] = ids
    index["registry"] = {"name": "W3C AAC Registry", "url": "https://www.w3.org/TR/aac-registry/", "identifier": "BCI-AV number",
                         "note": "ids maps the BCI-AV number of a word to its symbol file; used by the extra vocabulary (vocabulary-extra.js)"}
    new_index = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    js_path = os.path.join(FE, "vocabulary-extra.js")
    if "--check" in sys.argv:
        same = open(js_path, encoding="utf-8").read() == js and open(index_path, encoding="utf-8").read() == new_index
        print("vocabulary files match the table" if same else "vocabulary files DIFFER from the table"); sys.exit(0 if same else 1)
    open(js_path, "w", encoding="utf-8").write(js); open(index_path, "w", encoding="utf-8").write(new_index)
    print("wrote", n, "words,", len(ids), "symbol ids")


if __name__ == "__main__":
    main()
