#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
for pair in glioma:evolution losses:inverse; do
    file=${pair%:*}.py
    sed -i '/# Extension point/,$d' "$file"
    echo '    # Extension point' >> "$file"
    cat "$here/${pair#*:}" >> "$file"
done
