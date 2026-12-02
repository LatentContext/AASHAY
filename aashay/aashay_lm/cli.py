"""aashay command line.  Works on a model bundle (index/ + data/, see aashay/phone/build_bundle.py); CPU only.
   aashay info     --bundle DIR
   aashay predict  --bundle DIR --lang hi --context "मुझे पानी" [--prefix च] [--top 5]
   aashay unjumble --bundle DIR --lang en --chips water want I [--beam 32] [--keep-delta 1.0]
   aashay ksr      --bundle DIR --lang hi --file messages.txt [--limit N]       (one normalised message per line)
   aashay start | status | stop     the AASHAY board from an installed package (pip install "aashay_aac[app]"; see aashay_lm/serve.py)"""
import argparse, json, sys
from . import __version__
from .bundle import Bundle

def main(argv=None):
    ap = argparse.ArgumentParser(prog="aashay", description=__doc__.split("\n")[0]); ap.add_argument("--version", action="version", version=f"aashay {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from . import serve; serve.add_arguments(sub)
    for name in ("info", "predict", "unjumble", "ksr"):
        p = sub.add_parser(name); p.add_argument("--bundle", required=True, help="model bundle directory")
        if name != "info": p.add_argument("--lang", required=True, choices=["en", "hi", "mr", "gu"])
        if name == "predict": p.add_argument("--context", default=""); p.add_argument("--prefix", default=""); p.add_argument("--top", type=int, default=5)
        if name == "unjumble": p.add_argument("--chips", nargs="+", required=True); p.add_argument("--beam", type=int, default=32); p.add_argument("--keep-delta", type=float, default=1.0)
        if name == "ksr": p.add_argument("--file", required=True); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd in ("start", "status", "stop"): return serve.run(a)
    b = Bundle(a.bundle)
    if a.cmd == "info": print(json.dumps({"version": __version__, "bundle": b.path, "languages": b.languages()}, ensure_ascii=False)); return 0
    if a.cmd == "predict": print(json.dumps({"lang": a.lang, "context": a.context, "prefix": a.prefix, "suggestions": b.predict(a.lang, a.context.split(), a.prefix, a.top)}, ensure_ascii=False)); return 0
    if a.cmd == "unjumble": print(json.dumps(b.unjumble(a.lang, a.chips, a.beam, a.keep_delta), ensure_ascii=False)); return 0
    if a.cmd == "ksr":
        with open(a.file, encoding="utf-8") as f: msgs = [l.strip() for l in f if l.strip()]
        msgs = msgs[:a.limit] if a.limit else msgs; k, lit, cost = b.ksr(a.lang, msgs); print(json.dumps({"lang": a.lang, "messages": len(msgs), "ksr5": round(k, 2), "literal_actions": lit, "prediction_actions": cost})); return 0
    return 2

if __name__ == "__main__": sys.exit(main())
