#!/bin/bash
set -eu
c=$(dirname "$(realpath "$0")")
id=bme-132-medicalphysi-compressed-radiothera
t=$(realpath "$c/../../../../tasks/$id")
mkdir -p "$c/probe2/engine"
for mod in factors optimization; do cat "$t/tests/$mod.prefix" "$t/solution/$mod.inc" > "$c/probe2/engine/$mod.py"; done
sed -i 's/20.0, 140.0, 135.0/35.0, 550.0, 135.0/;s/data, 100)/data, 280)/' "$c/probe2/engine/factors.py"
sed 's/reg = 0.05$/reg = 0.34/' "$t/solution/course.py" > "$c/probe2/engine/course.py"
bash "$c/manual.sh" probe2
