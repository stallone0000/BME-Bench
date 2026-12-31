#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
T=../../tasks/$id
python3 -B finish.py
(cd "$T"; sha256sum --check <(sed -n '/^[a-f0-9]\{64\}  /p' "../../authoring/$id/PUBLIC-HANDOFF.md"))
for file in "$T"/solution/solve.sh "$T"/tests/test.sh a-controls/*/*.sh; do bash -n "$file"; done
cat A-STATUS.json
