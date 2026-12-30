#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t="$(dirname "$(dirname "$a")")/tasks/$(basename "$a")"
mkdir -p "$a/unseen"
cp "$t"/tests/* "$a/unseen/"
sed -i 's/^SEED = 740925$/SEED = 376194829/' "$a/unseen/grade.py"
diff -u "$t/tests/grade.py" "$a/unseen/grade.py" || true
