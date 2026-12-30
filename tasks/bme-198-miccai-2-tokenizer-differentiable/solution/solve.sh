#!/bin/bash
set -euo pipefail
cd /workspace
src=$(cd "$(dirname "$0")" && pwd)
sed -i '/^# === Extension point ===/q' codec/svr.py
sed -i '/^# === Extension point ===/q' codec/tta.py
cat "$src/compressor.py" >> codec/svr.py
cat "$src/response.py" >> codec/tta.py
