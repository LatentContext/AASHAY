"""Dev keystroke savings of language-model score files under three rankings, on the same candidate rows (PLAN_V2 L4/L5 gates):
   mix   = the deployed fixed mixture 0.1 * CPU + 0.9 * softmax(LM)
   lm    = the language model alone
   z     = lm + b * log(cpu share) + g * log(1 + remaining units)   (b, g read from the adapter file of listwise_ft.py, or --b/--g)
   python3 -I crossfit_eval_z.py LANG --lm lm_a0_dev.npy lm_l4a0_dev.npy [--sel union|cpu50] [--params ADAPTER.pt]   ->  prints, and writes results/crossfit_z_<LANG>_<tag>.json"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import crossfit_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("lang"); ap.add_argument("--lm", nargs="+", required=True); ap.add_argument("--sel", default="union"); ap.add_argument("--split", default="dev"); ap.add_argument("--b", type=float, default=None); ap.add_argument("--g", type=float, default=None)
ap.add_argument("--params", nargs="*", default=[], help="adapter files with b and g, one per --lm (or none)"); ap.add_argument("--ref", default="", help="lm file whose fixed mixture is the reference of the paired intervals (default: the first)"); ap.add_argument("--tag", default="")
a = ap.parse_args(); lang = a.lang; D = L.cf_dir(lang); inv, ulen = L.vocab(lang, D); S0 = L.Split(lang, a.split); sel = np.load(f"{D}/sel_{a.split}.npy"); cpu = S0.rank < 50
out = {"lang": lang, "split": a.split, "sel": a.sel, "systems": {}}; items = {}
for i, name in enumerate(a.lm):
    S = L.Split(lang, a.split, lm_name=name); ok = np.isfinite(S.lm) & (sel if a.sel == "union" else cpu); sub = L.Sub(S, ok); lm = S.lm[sub.ri].astype(np.float64)
    items[f"{name}|mix"] = L.replay_items(S, L.top_k_lists(S, sub, L.fixed_mix(S, sub)))
    items[f"{name}|lm"] = L.replay_items(S, L.top_k_lists(S, sub, lm))
    b, g = a.b, a.g
    if a.params and i < len(a.params) and a.params[i]:
        import torch; s = torch.load(a.params[i], map_location="cpu"); b, g = s.get("b"), s.get("g")
    if b is not None:
        sc = S.X[sub.ri, 0].astype(np.float64); prior = np.log(sc / np.maximum(sub.segsum(sc), 1e-12) + 1e-9); rem = np.maximum(ulen[S.cid[sub.ri]].astype(np.float64) - S.qtyp[sub.seg_q], 0)
        items[f"{name}|z(b={b:.3f},g={g:.3f})"] = L.replay_items(S, L.top_k_lists(S, sub, lm + b * prior + (g or 0.0) * np.log1p(rem)))
ref = items[f"{a.ref or a.lm[0]}|mix"]
for k, it in items.items(): out["systems"][k] = {"ksr": L.ksr_of(it), "minus_ref_ci95": L.boot_diff(it, ref, reps=2000) if it is not ref else None}; print(f"{k:45s} {out['systems'][k]['ksr']:6.2f}  {out['systems'][k]['minus_ref_ci95']}")
json.dump(out, open(f"{L.AAS}/results/crossfit_z_{lang}{a.tag}.json", "w"), indent=1)
