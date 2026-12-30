#!/bin/bash
set -eu
cd /workspace
source_dir="$(cd "$(dirname "$0")" && pwd)"
for file in optimization factors; do
    sed -i '/# Extension point/,$ { /# Extension point/!d; }' "engine/$file.py"
    cat "$source_dir/$file.inc" >> "engine/$file.py"
done
cp "$source_dir/course.py" engine/
cp "$source_dir"/_*.py engine/
