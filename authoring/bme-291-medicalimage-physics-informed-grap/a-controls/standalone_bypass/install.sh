#!/bin/bash
set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
for f in main.py transforms/fem.py; do sed -i '/^# --- implementation ---$/q' "$f"; done
cat "$src/background.py" >> main.py
sed -i '/^    from transforms.fem import reconstruct$/d' main.py
cat "$src/reconstruct.py" >> main.py
python3 -B smoke.py
