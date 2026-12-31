#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
./build.sh >repair/build.log 2>&1
python3 audit.py
python3 freeze.py
cat repair/holdout.seed
./blind.sh >repair/blind.log 2>&1 & blind=$!
(./run.sh dev1 oracle && ./run.sh dev2 oracle) >repair/dev.log 2>&1 & dev=$!
(./run.sh smoke smoke && ./run.sh strong_competent_baseline strong_competent_baseline && ./run.sh decoupled_or_static decoupled_or_static && ./run.sh regression regression) >repair/controls.log 2>&1 & active=$!
(./run.sh nop nop && ./run.sh standalone_bypass standalone_bypass) >repair/starter.log 2>&1 & starter=$!
wait "$dev"
wait "$blind"
wait "$active"
wait "$starter"
python3 summary.py dev1 dev2 blind1 blind2
