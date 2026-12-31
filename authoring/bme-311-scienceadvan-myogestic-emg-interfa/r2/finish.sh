#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
export t=$(dirname "$(dirname "$(dirname "$PWD")")")/tasks/$id
controls=(strong_competent_baseline independent_baseline decoupled_or_static standalone_bypass nop)
for name in "${controls[@]}"; do mv "results/$name" interim/results/; done
mv controls.log jobs harbor-*.log interim/
python3 setcontract.py
python3 limits.py
python3 inventory.py
docker build -t bmebench-a-$id:dev "$t/environment" >build.log 2>&1
./freeze.sh
cp "$t/tests/run_verifier.py" recalibration/
./gate.sh dev >dev.log &
./gate.sh fresh >fresh.log &
./gate.sh controls >controls.log &
( for agent in oracle nop; do
    harbor run -p "$t" -a "$agent" -o "$PWD/jobs" --job-name sql-bme311-$agent --force-build --delete -q >harbor-$agent.log 2>&1
done ) &
wait
