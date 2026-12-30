#!/bin/bash
set -eu
a=$PWD/authoring/bme-175-naturecommun-high-resolution-detec
b="$a/a-controls/strong_competent_baseline"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp "$b"/* "$scratch"
for param in '0.8 0.1 1.35' '1.05 0.1 1.5' '1.25 0.2 1.7' '1.1 0.25 1.2'; do
    read -r pen offset bonus <<< "$param"
    sed -e "s/0[.]8,0,[.]09/$pen,0,.09/" -e "s/base+0[.]1,/base+$offset,/" -e "s/ll + 1[.]35[*]/ll + $bonus*/" "$b/postprocessing.py" > "$scratch/postprocessing.py"
    echo "$param"
    bash "$a/measure.sh" 397105 "$scratch" | tail -1
done
