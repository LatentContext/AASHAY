#!/usr/bin/env bash
# Builds the pip package (wheel + sdist) from a clean staging copy, so that no local path, user name or build time ends up inside it.
#   bash aashay/build_package.sh [OUTPUT_DIR]        (default: dist/ at the repository root, which git ignores)
# Needs: python3 -m pip install build
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/../dist}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -r "$HERE/aashay_lm" "$STAGE/"
# only the tests that run from an installed package: test_vocabulary_extra.py checks files of the repository's frontend
mkdir "$STAGE/tests" && cp "$HERE/tests/run_all.py" "$HERE/tests/test_client.py" "$HERE/tests/test_harness.py" "$STAGE/tests/"
cp "$HERE/pyproject.toml" "$HERE/README_PACKAGE.md" "$HERE/LICENSE" "$HERE/MANIFEST.in" "$STAGE/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
# the source archive records the owner of each file: force a neutral one
printf '[sdist]\nowner = root\ngroup = root\n' > "$STAGE/setup.cfg"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1767225600}"   # fixed time stamp (2026-01-01 UTC) for the files inside the wheel
python3 -m build --outdir "$OUT" "$STAGE"
echo "built into: $OUT"
