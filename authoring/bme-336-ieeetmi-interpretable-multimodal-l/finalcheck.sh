#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [ ! -s logs/dev3.txt ]; do sleep 5; done
./run.sh oracle dev4
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do ./run.sh "$c" "$c"; done
