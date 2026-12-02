#!/usr/bin/env bash
# Builds the pip package (wheel + sdist) from a clean staging copy, so that no local path, user name or build time ends up inside it.
#   bash aashay/build_package.sh [OUTPUT_DIR]        (default: dist/ at the repository root, which git ignores)
# The package holds the research core (aashay_lm) and the web board (aashay_app: indic-generative-aac/backend and /frontend).
# Needs: python3 -m pip install build
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/.."
OUT="${1:-$REPO/dist}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -r "$HERE/aashay_lm" "$STAGE/"
# only the tests that run from an installed package: test_vocabulary_extra.py checks files of the repository's frontend
mkdir "$STAGE/tests" && cp "$HERE/tests/run_all.py" "$HERE/tests/test_client.py" "$HERE/tests/test_harness.py" "$HERE/tests/test_serve.py" "$STAGE/tests/"
cp "$HERE/pyproject.toml" "$HERE/README_PACKAGE.md" "$HERE/LICENSE" "$HERE/MANIFEST.in" "$STAGE/"
cp "$REPO/NOTICE.md" "$STAGE/"
# the web board: the server and the page, laid out as in the repository so that the server finds its files
APP="$STAGE/aashay_app/indic-generative-aac"
mkdir -p "$APP" && cp "$HERE/aashay_app/__init__.py" "$STAGE/aashay_app/"
cp -r "$REPO/indic-generative-aac/backend" "$REPO/indic-generative-aac/frontend" "$APP/"
# not part of the package: tests, training and evaluation scripts, shell helpers, the repository launcher (replaced by `aashay start`)
find "$APP/backend" -maxdepth 1 \( -name 'test_*.py' -o -name 'build_large_hmm.py' -o -name 'train_hmm_large.py' -o -name 'evaluate.py' \
     -o -name 'run_local.py' -o -name '*.sh' -o -name 'requirements-personal.txt' \) -delete
find "$STAGE" \( -name __pycache__ -o -name '*.pyc' -o -name '.DS_Store' \) -prune -exec rm -rf {} +
# the source archive records the owner of each file: force a neutral one
printf '[sdist]\nowner = root\ngroup = root\n' > "$STAGE/setup.cfg"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1767225600}"   # fixed time stamp (2026-01-01 UTC) for the files inside the wheel
python3 -m build --outdir "$OUT" "$STAGE"
echo "built into: $OUT"
