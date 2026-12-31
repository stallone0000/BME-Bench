#!/bin/sh
set -eu
src=$(dirname "$0")
cd /workspace
sed -i '/^# === EDITABLE HEAD ===$/q' transhead.py
cat "$src/transhead.py" >> transhead.py
cp "$src/model_builder.py" .
