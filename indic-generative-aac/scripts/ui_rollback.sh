#!/usr/bin/env bash
# Roll the interface back (or forward) in about a second. No server restart: the frontend is served uncached.
#   ui_rollback.sh classic        everybody gets the previous layout (also overrides saved personal choices)
#   ui_rollback.sh pro            everybody gets the new layout again
#   ui_rollback.sh status         show what the default is
#   ui_rollback.sh restore-files  put the frontend files back to the tagged state (git tag ui-before-redesign); the new
#                                 files stay on disk but nothing references them any more
# Single users can also press Ctrl+Alt+U in the app, use Settings > Preferences > Interface, or open /?ui=classic.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FILE="$ROOT/frontend/ui-mode.js"
start=$(date +%s.%N)
case "${1:-status}" in
  classic|pro)
    python3 - "$FILE" "$1" <<'PY'
import re, sys
path, mode = sys.argv[1], sys.argv[2]
s = open(path, encoding="utf-8").read()
s = re.sub(r"const DEFAULT = '[a-z]+';", f"const DEFAULT = '{mode}';", s, count=1)
epoch = int(re.search(r"const EPOCH = (\d+);", s).group(1)) + 1
s = re.sub(r"const EPOCH = \d+;", f"const EPOCH = {epoch};", s, count=1)
open(path, "w", encoding="utf-8").write(s)
print(f"default is now '{mode}' for everybody (epoch {epoch}); reload the page")
PY
    ;;
  restore-files)
    cd "$ROOT/.."
    git checkout ui-before-redesign -- indic-generative-aac/frontend
    echo "frontend files restored from tag ui-before-redesign (working tree changed, nothing committed); reload the page"
    ;;
  status)
    grep -E "const (DEFAULT|EPOCH) =" "$FILE"
    ;;
  *) echo "usage: $0 classic|pro|status|restore-files" >&2; exit 2 ;;
esac
printf 'done in %.2f s\n' "$(echo "$(date +%s.%N) - $start" | bc)"
