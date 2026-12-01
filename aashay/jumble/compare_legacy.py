"""Existing word-order route of the app against the new system on the SAME test sentences (the sample eval_legacy.py scored), paired.
   python3 -I compare_legacy.py [--tex FILE]
Reads results/legacy_route_test.json (eval_legacy.py), results/per_item_jumble_combined_mix_test_<lang>.json (final system: neural + n-gram rescoring, per-language mix; combine_nbest.py --dump-items) and
results/per_item_jumble_neural_mix_test_<lang>_beam8.json (neural solver alone).  Writes results/legacy_vs_new_test.json and prints a table; with --tex it fills the % BEGIN/END TABLE5 block of the supplementary document.
Intervals: paired bootstrap over the sampled sentences (10,000 resamples, seed 5) of (new minus existing) exact match."""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); LANGS = ["en", "hi", "mr", "gu"]
leg = json.load(open(f"{RES}/legacy_route_test.json", encoding="utf-8")); out = {"sample_per_language": leg["n_per_language"], "seed": leg["seed"], "timeout_s": leg["timeout_s"], "languages": {}}
def boot(x, y, reps=10000, seed=5):
    rnd = random.Random(seed); n = len(x); d = []
    for _ in range(reps): ix = [rnd.randrange(n) for _ in range(n)]; d.append(100 * sum(x[i] - y[i] for i in ix) / n)
    d.sort(); return [round(d[int(.025 * reps)], 1), round(d[int(.975 * reps) - 1], 1)]
rows = []
for l in LANGS:
    if l not in leg["languages"]: continue
    L = {r["id"]: r for r in leg["languages"][l]["rows"]}; ids = list(L)
    fin = {r["id"]: r for r in json.load(open(f"{RES}/per_item_jumble_combined_mix_test_{l}.json", encoding="utf-8"))}; neu = {r["id"]: r for r in json.load(open(f"{RES}/per_item_jumble_neural_mix_test_{l}_beam8.json", encoding="utf-8"))}
    ex = [int(L[i]["exact"]) for i in ids]; nf = [int(fin[i]["exact"]) for i in ids]; nn = [int(neu[i]["exact"]) for i in ids]; st = {}
    for i in ids: st[L[i]["status"]] = st.get(L[i]["status"], 0) + 1
    e = {"items": len(ids), "existing_route_exact": round(100 * sum(ex) / len(ids), 1), "neural_alone_exact": round(100 * sum(nn) / len(ids), 1), "final_system_exact": round(100 * sum(nf) / len(ids), 1),
         "final_minus_existing_ci95": boot(nf, ex), "existing_status_counts": st, "existing_mean_seconds": leg["languages"][l]["mean_seconds"]}
    out["languages"][l] = e; rows.append((l, e))
json.dump(out, open(f"{RES}/legacy_vs_new_test.json", "w"), indent=1)
print("| language | sentences | existing route | neural solver alone | final system | final minus existing (95% CI) | existing route: answers by status |"); print("|---|---|---|---|---|---|---|")
for l, e in rows: print(f"| {l} | {e['items']} | {e['existing_route_exact']} | {e['neural_alone_exact']} | **{e['final_system_exact']}** | {e['final_minus_existing_ci95']} | {e['existing_status_counts']} |")
if "--tex" in sys.argv:
    path = sys.argv[sys.argv.index("--tex") + 1]; t = open(path, encoding="utf-8").read(); NAME = {"en": "English", "hi": "Hindi", "mr": "Marathi", "gu": "Gujarati"}
    body = "\n".join(f"{NAME[l]} & {e['items']} & {e['existing_route_exact']:.1f} & {e['neural_alone_exact']:.1f} & \\textbf{{{e['final_system_exact']:.1f}}} & {e['final_minus_existing_ci95'][0]:+.1f} to {e['final_minus_existing_ci95'][1]:+.1f} \\\\" for l, e in rows)
    env = r"""\begin{table}[ht]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrr}
\toprule
Language & Sentences & Existing route~$\uparrow$ & Neural alone~$\uparrow$ & Final system~$\uparrow$ & Final minus existing (95\% CI) \\
\midrule
%ROWS%
\bottomrule
\end{tabular}
\caption*{\textbf{Table 5.} Word-order solving on the same test sentences (exact match with the original sentence, \%, $\uparrow$ higher is better; a random sample per language, seed %SEED%). Existing route: the app's
current \texttt{/api/unjumble} path (English help-construction rules, the app's Qwen2.5-0.5B language model, then, for English only, the permutation decoder of the HMM; a sentence that needs more than %TO% seconds counts as unanswered). Final system:
constrained neural solver and n-gram rescoring, English from the first training run and Hindi, Marathi and Gujarati from the second. Interval: paired bootstrap over the sampled sentences. Exact match counts a valid reordering that differs from
the original as wrong for both systems.}
\end{table}
"""
    env = env.replace("%ROWS%", body).replace("%SEED%", str(leg["seed"])).replace("%TO%", str(leg["timeout_s"])); b, e_ = "% BEGIN TABLE5\n", "% END TABLE5\n"
    i = t.index(b) + len(b); j = t.index(e_); open(path, "w", encoding="utf-8").write(t[:i] + env + "\n" + t[j:]); print("patched", path)
