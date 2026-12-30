#!/bin/bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
for file in kinship heritability; do
    sed -i '/^# --- extension ---/q' "$file.py"
done
cat "$src/prepare.py" >> kinship.py
cat "$src/infer.py" >> heritability.py
