"""Human adjudication of jumble answers: exact match counts a correct reordering as wrong whenever the person who wrote the sentence ordered it differently, so a sample of the model's
"wrong" answers is rated by native speakers.  Blind design: the reviewer sees the shuffled units and two sentences in random order (the original and the model's answer), never which is which;
some rows carry a deliberately scrambled sentence instead of the model's answer, so a careless reviewer is detectable.
   python3 -I adjudication.py make    --tag _v2 --split dev [--beam 8] [--n 60] [--controls 12] [--seed 1] [--out ../results/adjudication] [--final]       (--final: answers of the whole system, see combine_nbest.py --dump-items)
         writes <out>/for_reviewers/<lang>_<split>_sheet.csv  (UTF-8 with BOM so spreadsheets show the scripts; give ONLY this folder, with ADJUDICATION_GUIDE.md, to the reviewers)
         and   <out>/keep_back/<lang>_<split>_KEY.csv  (says which sentence is the original and which is the model's: never give it to a reviewer)
   python3 -I adjudication.py analyze --tag _v2 --split dev --sheets reviewer1.csv reviewer2.csv [...] [--beam 8]
         reads the filled sheets (columns A_acceptable, B_acceptable with yes/no), the key and the per-item results; prints per language: acceptable rate of the model's wrong answers, agreement
         between reviewers (Cohen's kappa), control check, and the alternative-aware exact match = exact + (100 - exact) x acceptable rate, with a bootstrap 95% interval.
Acceptable means: a fluent, natural sentence in that language that keeps the meaning of the original.  The sheets are never used for training or for choosing a system."""
import argparse, csv, glob, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); LANGS = ["en", "hi", "mr", "gu"]
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "analyze"]); ap.add_argument("--tag", default="_v2"); ap.add_argument("--split", default="dev"); ap.add_argument("--beam", type=int, default=8)
ap.add_argument("--n", type=int, default=60); ap.add_argument("--controls", type=int, default=12); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--langs", nargs="+", default=LANGS)
ap.add_argument("--out", default=os.path.join(RES, "adjudication")); ap.add_argument("--sheets", nargs="*", default=[]); ap.add_argument("--final", action="store_true", help="rate the final system (neural + n-gram rescoring) instead of the neural solver alone"); a = ap.parse_args()
def items(lang): return {json.loads(l)["id"]: json.loads(l) for l in open(f"{HERE}/data/{lang}_{a.split}.jsonl", encoding="utf-8")}
def results(lang):
    p = f"{RES}/per_item_jumble_combined{a.tag}_{a.split}_{lang}.json" if a.final else f"{RES}/per_item_jumble_neural{a.tag}_{a.split}_{lang}_beam{a.beam}.json"       # --final: the answers of the whole system (neural + n-gram rescoring), from combine_nbest.py --dump-items
    return {r["id"]: r for r in json.load(open(p, encoding="utf-8"))}
def write_csv(path, rows, head):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
if a.cmd == "make":
    os.makedirs(f"{a.out}/for_reviewers", exist_ok=True); os.makedirs(f"{a.out}/keep_back", exist_ok=True)
    for lang in a.langs:
        it, rs = items(lang), results(lang); rnd = random.Random(f"{a.seed}-{lang}")
        wrong = sorted(i for i, r in rs.items() if not r["exact"]); rnd.shuffle(wrong); pick = wrong[:a.n]; ctrl = rnd.sample([i for i in sorted(rs) if i not in set(pick)], min(a.controls, len(rs)))
        rows, key = [], []
        for kind, ids in (("model", pick), ("scramble", ctrl)):
            for i in ids:
                gold = it[i]["text"]; other = rs[i]["pred"] if kind == "model" else None
                if kind == "scramble":
                    units = [u for u in it[i]["jumbled"]]
                    for _ in range(20):
                        rnd.shuffle(units); other = " ".join(units)
                        if other != gold: break
                first_is_gold = rnd.random() < 0.5; A, B = (gold, other) if first_is_gold else (other, gold)
                rows.append([i, lang, " | ".join(it[i]["jumbled"]), A, B, "", "", ""]); key.append([i, "gold" if first_is_gold else kind, kind, int(rs[i]["exact"])])
        order = list(range(len(rows))); rnd.shuffle(order); rows = [rows[k] for k in order]; key = [key[k] for k in order]
        write_csv(f"{a.out}/for_reviewers/{lang}_{a.split}_sheet.csv", rows, ["item_id", "lang", "shuffled_units", "sentence_A", "sentence_B", "A_acceptable (yes/no)", "B_acceptable (yes/no)", "notes"])
        write_csv(f"{a.out}/keep_back/{lang}_{a.split}_KEY.csv", key, ["item_id", "A_is", "other_is", "model_was_exact"])
        print(lang, len(pick), "model answers +", len(ctrl), "scrambled controls ->", f"{a.out}/for_reviewers/{lang}_{a.split}_sheet.csv (key kept in {a.out}/keep_back/)")
else:
    def kappa(x, y):
        n = len(x); po = sum(p == q for p, q in zip(x, y)) / n; pe = sum((sum(1 for p in x if p == v) / n) * (sum(1 for q in y if q == v) / n) for v in (0, 1))
        return (po - pe) / (1 - pe) if pe < 1 else 1.0
    for lang in a.langs:
        sheets = [s for s in a.sheets if os.path.basename(s).startswith(lang + "_") or f"/{lang}_" in s or os.path.basename(s).startswith(lang)]
        if not sheets: print(lang, "no filled sheet given"); continue
        key = {r["item_id"]: r for r in csv.DictReader(open(f"{a.out}/keep_back/{lang}_{a.split}_KEY.csv", encoding="utf-8-sig"))}; rs = results(lang); ratings = []
        for s in sheets:
            d = {}
            for r in csv.DictReader(open(s, encoding="utf-8-sig")):
                ya, yb = r["A_acceptable (yes/no)"].strip().lower().startswith("y"), r["B_acceptable (yes/no)"].strip().lower().startswith("y"); k = key[r["item_id"]]
                d[r["item_id"]] = (ya, yb) if k["A_is"] == "gold" else (yb, ya)     # stored as (gold acceptable, other acceptable)
            ratings.append(d)
        ids = [i for i in key if all(i in d for d in ratings)]; mod = [i for i in ids if key[i]["other_is"] == "model"]; con = [i for i in ids if key[i]["other_is"] == "scramble"]
        acc = {i: sum(d[i][1] for d in ratings) / len(ratings) for i in mod}                         # share of reviewers who accept the model's answer (0, 0.5, 1)
        p = sum(acc.values()) / max(1, len(acc)); e = 100 * sum(r["exact"] for r in rs.values()) / len(rs)
        bs = []; rnd = random.Random(5)
        for _ in range(5000): bs.append(sum(acc[rnd.choice(mod)] for _ in mod) / max(1, len(mod)))
        bs.sort(); lo, hi = bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]
        out = {"lang": lang, "reviewers": len(ratings), "rated_model_answers": len(mod), "accepted_share": round(100 * p, 1), "accepted_share_ci95": [round(100 * lo, 1), round(100 * hi, 1)], "exact_match": round(e, 2),
               "alternative_aware_exact": round(e + (100 - e) * p, 2), "alternative_aware_ci95": [round(e + (100 - e) * lo, 2), round(e + (100 - e) * hi, 2)],
               "control_scrambled_accepted_share": round(100 * sum(sum(d[i][1] for d in ratings) / len(ratings) for i in con) / max(1, len(con)), 1), "gold_rejected_share": round(100 * sum(1 - sum(d[i][0] for d in ratings) / len(ratings) for i in ids) / max(1, len(ids)), 1)}
        if len(ratings) >= 2: out["kappa_first_two_reviewers_on_model_answers"] = round(kappa([int(ratings[0][i][1]) for i in mod], [int(ratings[1][i][1]) for i in mod]), 3)
        print(json.dumps(out, ensure_ascii=False))
