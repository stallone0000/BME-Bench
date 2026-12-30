#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
for name in decoder evaluation_hook; do
    sed -i '/^# === EDIT BELOW ===/q' "$name.py"
    cat "$src/$name.py" >>"$name.py"
done
