#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$a/../../tasks/$id
python3 report.py
mkdir stress
mv dev dev2 unseen unseen2 second second2 third third2 unseen_tests second_tests third_tests freeze.sha256 unseen.txt second.txt third.txt pending.json tables.md final checked.log build.log harbor-release*.log stress/
mkdir stress/harbor
mv harbor/*release* stress/harbor/
cp "$t/environment/CONTRACT.md" "$t/tests/generator.py" stress/
python3 stabilize.py
python3 audit.py
(cd "$t"; find . -type f -print0|sort -z|xargs -0 sha256sum)>freeze.sha256
for n in unseen; do python3 hold.py "${n}_tests" |tee "$n.txt"; done
./build.sh >build.log 2>&1
