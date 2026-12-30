#!/bin/bash
set -euo pipefail
cd /workspace
src="$(dirname "$(realpath "$0")")"
for part in "inheritance:map" "consistency:repeat"; do
    file="${part%:*}.py"
    sed -i '/^# EDIT BELOW$/q' "$file"
    cat "$src/${part#*:}.py" >> "$file"
done
