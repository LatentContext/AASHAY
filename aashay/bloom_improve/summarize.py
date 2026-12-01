"""Tables of the BLOOM improvement ladder, from results/bloom_sweep_en_dev.json (run_ladder.py) and results/lm_ksr_bi_dev.json (its keystroke-savings step).
   python3 -I summarize.py          -> results/BLOOM_IMPROVE_DEV.md and a printout
Nothing here selects anything; the decisions are the ones run_ladder.py recorded under its fixed rules."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); d = json.load(open(f"{RES}/bloom_sweep_en_dev.json", encoding="utf-8"))
out = ["# BLOOM improvement ladder, English development set (335 sentences; per-character perplexity, lower is better)", ""]
out += ["## All adapters trained", "", "| run | model | rank | lr | batch tokens | dropout | start token | casing | seed | frozen start | best dev perplexity | best at | seconds |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for n, r in sorted(d["runs"].items(), key=lambda kv: kv[1]["best_dev"]):
    c = r["cfg"]; out.append(f"| {n} | {c['model'].split('/')[-1]} | {c['rank']} | {c['lr']:g} | {c['tok']} | {c['drop']:g} | {c['bos'] or 'default'} | {c['case']} | {c['seed']} | {r['start_dev']} | **{r['best_dev']:.4f}** | {r['best_at']} | {r['seconds']} |")
out += ["", "Reference on the same text (not trained here): shipped BLOOM adapter 2.2246, BLOOM frozen with the old start token 3.6402, OPT frozen 2.8580, OPT adapter of the earlier same-recipe control 2.2964.", ""]
dec = d.get("decisions", {})
if "format" in dec: f = dec["format"]; out += ["## Decisions", "", f"* format: anchor spread over three seeds {f['seed_sd']:.4f}, threshold {f['threshold']:.4f}; dev {json.dumps({k: round(v, 4) for k, v in f['dev'].items()})}; chosen **{f['chosen']}** {f['args']}"]
if "recipe" in dec: r = dec["recipe"]; out += [f"* recipe grid (dev): {json.dumps({k: round(v, 4) for k, v in r['grid_dev'].items()})}; best cell rank {r['best_cell'][0]}, lr {r['best_cell'][1]:g}; options {json.dumps({k: round(v, 4) for k, v in r['options_dev'].items()})}; chosen **{r['chosen']}** = run {r['run']}, cfg {r['cfg']}"]
if "seeds" in dec: s = dec["seeds"]; out += [f"* five seeds of the best recipe: dev {[round(x, 4) for x in s['dev']]}, mean {s['mean']:.4f}, spread (sd) {s['sd']:.4f}; seed soup (rank 5r) dev **{s['soup5_dev']:.4f}**"]
if "opt_best" in dec: o = dec["opt_best"]; out += [f"* equal-effort OPT-350m: best run {o['run']} dev **{o['dev']:.4f}**; all {json.dumps({k: round(v, 4) for k, v in o['all'].items()})}"]
k = d.get("ksr_dev")
if k:
    out += ["", "## Keystroke savings on the development messages (KSR@5, higher is better; shortlist of 50 from the v3 CPU predictor; deployed mixture 0.1 CPU + 0.9 LM unless the name says otherwise)", "", "| system | KSR | minus shipped adapter (95% CI) |", "|---|---|---|"]
    for name, v in sorted(k.items(), key=lambda kv: (kv[0].count(":"), -kv[1]["ksr5"])):
        out.append(f"| {name} | {v['ksr5']:.2f} | {v.get('minus_baseline_ci95', 'reference' if name == 'v3:shipped' else '')} |")
txt = "\n".join(out) + "\n"; open(f"{RES}/BLOOM_IMPROVE_DEV.md", "w", encoding="utf-8").write(txt); print(txt)
