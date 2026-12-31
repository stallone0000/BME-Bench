#!/bin/sh
set -eu
cd /workspace
for f in stem.py predictor.py; do
    sed -i '/^# --- editable extension ---$/q' "$f"
    cat "/solution/$f" >> "$f"
done
