#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 handoff.py
./run.sh build
./audit-repair.sh &
p0=$!
./run.sh devFinal1 devFinal2 &
p1=$!
./run.sh blind1 blind2 &
p2=$!
./run.sh strong_competent_baseline &
p3=$!
./run.sh nop standalone_bypass decoupled_or_static &
p4=$!
./run.sh unseenFinal freshFinal &
p5=$!
./run.sh reserve1 reserve2 &
p6=$!
for p in "$p0" "$p1" "$p2" "$p3" "$p4" "$p5" "$p6"; do wait "$p"; done
