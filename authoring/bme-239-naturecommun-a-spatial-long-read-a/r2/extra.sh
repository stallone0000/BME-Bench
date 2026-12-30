#!/bin/bash
set -eu
cd "$(dirname "$0")"
./seed.sh "add-$1" "$2"
sed -i 's/PANELS = 19/PANELS = 8/;s/+ panel_idx \* 97/+ (panel_idx + 11) * 97/' "add-$1/tests/sim.py"
./run.sh oracle "add-$1/logs" "$PWD/add-$1/tests"
