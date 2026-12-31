#!/bin/bash
set -euo pipefail
cd /workspace
base="$(dirname "$(realpath "$0")")"
for file in rcmodel selector; do
    sed -i '/^# === EXTENSION ===$/q' "core/$file.py"
    cat "$base/$file.py" >>"core/$file.py"
done
