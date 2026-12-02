"""Pre-publication check of a source tree: secrets, personal paths and addresses, oversized files, files that must never be public.
   python3 scripts/check_release.py [--root .] [--deny word ...] [--allow text ...]       exit code 1 when something needs a decision
Symbolic links (the local model and data links) are listed but never followed.  --deny takes extra words to look for (author or institution names for a double-blind submission); --allow takes exact texts that are removed before the denied words are searched (a reference that is meant to stay)."""
import argparse, os, re, sys
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{25,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})")
HOME_PATH = re.compile(r"(/home/[a-z][a-z0-9_-]*/|/media/[a-z][a-z0-9_-]*/|/Users/[A-Za-z][A-Za-z0-9_-]*/|[A-Z]:\\Users\\)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
OK_EMAIL = re.compile(r"@(example\.(com|org)|users\.noreply\.github\.com|localhost|noreply\.github\.com)$|^git@github\.com$|^[^@]*@[0-9.]+$")
FORBIDDEN = re.compile(r"(^|/)(\.env[^/]*|.*\.pem|.*\.key|.*webui_secret.*|settings\.local\.json|openai_api_key|connection\.json)$|\.cloudflare/|\.agents/", re.I)
TEXT = (".py", ".sh", ".md", ".json", ".js", ".html", ".css", ".toml", ".txt", ".yml", ".yaml", ".cfg", ".tsv", ".csv", ".jsx", ".svg")
SKIP_DIRS = {".git", "__pycache__", "node_modules"}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--deny", nargs="*", default=[]); ap.add_argument("--allow", nargs="*", default=[]); ap.add_argument("--big-mb", type=float, default=10.0); a = ap.parse_args()
    root = os.path.abspath(a.root); deny = [re.compile(re.escape(w), re.I) for w in a.deny]; allow = [re.compile(re.escape(w), re.I) for w in a.allow]; findings = []; links = []; total = 0; files = 0
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for x in list(dirs):
            if os.path.islink(os.path.join(d, x)): links.append(os.path.relpath(os.path.join(d, x), root)); dirs.remove(x)
        for f in fs:
            p = os.path.join(d, f); rel = os.path.relpath(p, root)
            if os.path.islink(p): links.append(rel); continue
            files += 1; size = os.path.getsize(p); total += size
            if FORBIDDEN.search(rel): findings.append(("forbidden file", rel, ""))
            if size > a.big_mb * 1e6: findings.append(("big file %.0f MB" % (size / 1e6), rel, ""))
            if any(w.search(rel) for w in deny): findings.append(("denied word in name", rel, ""))
            if not rel.endswith(TEXT) or size > 6e6: continue
            try: text = open(p, encoding="utf-8", errors="ignore").read()
            except OSError: continue
            for kind, rx in (("secret", SECRET), ("personal path", HOME_PATH)):
                for m in rx.finditer(text): findings.append((kind, rel, text[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")))
            for m in EMAIL.finditer(text):
                if not OK_EMAIL.search(m.group(0)): findings.append(("email address", rel, m.group(0)))
            checked = text
            for rx in allow: checked = rx.sub("", checked)
            for rx in deny:
                for m in rx.finditer(checked): findings.append(("denied word", rel, checked[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")))
    print(f"{files} files, {total / 1e6:.1f} MB checked under {root}; {len(links)} local links (not followed)")
    for l in sorted(links): print("  link:", l)
    by = {}
    for k, r, c in findings: by.setdefault(k, []).append((r, c))
    for k, v in by.items():
        print(f"\n{k}: {len(v)}")
        for r, c in v[:25]: print("  ", r, "|", c[:110])
        if len(v) > 25: print(f"   ... and {len(v) - 25} more")
    print("\nOK: nothing to decide" if not findings else f"\n{len(findings)} findings need a decision")
    sys.exit(1 if findings else 0)
if __name__ == "__main__": main()
