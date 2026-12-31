#!/bin/bash
set -eu
cd /workspace
base=$(dirname "$(realpath "$0")")
for pair in normalization:restore losses:reconcile; do
    file=${pair%:*}.py
    method=${pair#*:}
    sed -i "/^    def $method(/,\$d" "$file"
    cat "$base/$method.inc" >> "$file"
done
