#!/bin/bash
set -eu
cd /workspace
for name in decoder evaluation_hook; do
    sed -i '/^# === EDIT BELOW ===/q' "$name.py"
    cat "/controls/strong_competent_baseline/$name.py" >>"$name.py"
done
