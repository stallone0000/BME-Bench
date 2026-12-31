#!/bin/sh
set -e
# Build a complete alternative predictor without changing either extension.
mkdir -p alternate
cp *.py alternate/
cd alternate
for m in prototype guidance; do
    sed -i '/^# Editable extension/q' "$m.py"
    cat "/a/a-controls/strong_competent_baseline/$m.inc" >> "$m.py"
done
python3 smoke.py
