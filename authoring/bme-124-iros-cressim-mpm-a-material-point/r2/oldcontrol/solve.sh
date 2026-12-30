#!/bin/sh
set -eu
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
cd /workspace
for pair in constitutive_models:stress mpm_rigid_contact:contact; do
    f=core/${pair%:*}.h
    sed -i '/^\/\/ Extension point/,$d' "$f"
    echo "// Extension point" >> "$f"
    cat "$here/${pair#*:}.inc" >> "$f"
done
cp "$here/identify.cpp" .
