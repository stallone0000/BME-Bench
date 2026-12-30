#!/bin/bash
set -eu
c=$(dirname "$(realpath "$0")")
id=bme-132-medicalphysi-compressed-radiothera
t=$(realpath "$c/../../../../tasks/$id")
mkdir -p "$c/probe/engine"
for mod in factors optimization; do cat "$t/tests/$mod.prefix" "$t/solution/$mod.inc" > "$c/probe/engine/$mod.py"; done
sed -i 's/20.0, 140.0, 135.0/35.0, 550.0, 135.0/;s/data, 100)/data, 280)/' "$c/probe/engine/factors.py"
sed 's/cost = 1.0$/cost = 4.0/' "$t/solution/course.py" > "$c/probe/engine/course.py"
bash "$c/manual.sh" probe
