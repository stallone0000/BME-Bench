#!/bin/bash
set -euo pipefail
mkdir "$1"
cp -r "$t/tests" "$t/environment/CONTRACT.md" "$1/"
mv unseen unseen.offset limits.json frozen.* final-image.txt build.log b-regrade.json "$1/"
for f in results/unseen* results/dev*; do
    test ! -d "$f" || mv "$f" "$1/"
done
