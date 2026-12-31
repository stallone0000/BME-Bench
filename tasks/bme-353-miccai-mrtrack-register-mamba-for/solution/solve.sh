#!/bin/sh
set -eu
src=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/^# === EDITABLE HEAD ===$/q' transhead.py
cat "$src/transhead.py" >> transhead.py
cp "$src/model_builder.py" .
