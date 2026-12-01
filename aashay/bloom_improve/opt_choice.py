"""Which OPT-350m fine-tune represents OPT in the final Hindi / Marathi / Gujarati comparison.
Two runs exist per language, both trained on the same training sentences with the same recipe (LoRA rank 64, lr 2e-4): 3 epochs (ckpt/opt_indic) and 6 epochs (ckpt/opt_indic6).  The one with the lower DEV character
perplexity of its own best epoch is used, so the baseline is not handicapped by early stopping and the test set plays no part in the choice.  Writes results/opt_indic_adapter_choice.json.
   from opt_choice import adapter;  adapter("hi")  ->  path of the chosen adapter_final.pt        python3 -I opt_choice.py   (prints and writes the table)"""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); AAS = os.path.abspath(os.path.join(HERE, "..")); TR = f"{AAS}/train"; RES = f"{AAS}/results"
def _run(lang, tag, ckdir):
    log = f"{TR}/logs/{tag}.log"; best = None
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.search(r"best epoch (\d+) dev char-ppl ([0-9.]+) -> adapter_final.pt", line)
        if m: best = (int(m.group(1)), float(m.group(2)))
    assert best, f"no final line in {log}"
    return {"dir": f"{TR}/ckpt/{ckdir}/{lang}", "log": log, "best_epoch": best[0], "dev_char_ppl": best[1], "adapter": f"{TR}/ckpt/{ckdir}/{lang}/adapter_final.pt"}
def table():
    out = {}
    for lang in ("hi", "mr", "gu"):
        a, b = _run(lang, f"opt_{lang}", "opt_indic"), _run(lang, f"opt_{lang}6", "opt_indic6"); pick = b if b["dev_char_ppl"] < a["dev_char_ppl"] else a
        out[lang] = {"three_epoch_run": a, "six_epoch_run": b, "chosen": "six_epoch_run" if pick is b else "three_epoch_run", "adapter": pick["adapter"], "dev_char_ppl": pick["dev_char_ppl"]}
    return out
def adapter(lang): return table()[lang]["adapter"]
if __name__ == "__main__":
    t = table(); json.dump(t, open(f"{RES}/opt_indic_adapter_choice.json", "w"), indent=1)
    for l, r in t.items(): print(l, "3 epochs: dev ppl", r["three_epoch_run"]["dev_char_ppl"], f"(best epoch {r['three_epoch_run']['best_epoch']})", "| 6 epochs:", r["six_epoch_run"]["dev_char_ppl"], f"(best epoch {r['six_epoch_run']['best_epoch']})", "->", r["chosen"])
