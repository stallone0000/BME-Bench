#!/bin/bash
set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
for f in main.py transforms/fem.py; do sed -i '/^# --- implementation ---$/q' "$f"; done
cat "$src/background.py" >> main.py
cat "$src/reconstruct.py" >> transforms/fem.py
python3 -B smoke.py
