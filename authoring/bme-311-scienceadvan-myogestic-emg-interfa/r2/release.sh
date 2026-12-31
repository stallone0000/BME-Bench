#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
export t=$(dirname "$(dirname "$(dirname "$PWD")")")/tasks/$id
controls=(strong_competent_baseline independent_baseline decoupled_or_static standalone_bypass nop)
mkdir -p validation/results
for name in "${controls[@]}" dev-1 dev-2 fresh-1 fresh-2; do mv "results/$name" validation/results/; done
mv controls.log jobs harbor-*.log fresh seed freeze.sha256 dev.log fresh.log validation/
cp "$t/environment/CONTRACT.md" validation/
cp -r "$t/tests" validation/tests
python3 setcontract.py
python3 limits.py
python3 inventory.py
docker build -t bmebench-a-$id:dev "$t/environment" >build.log 2>&1
./freeze.sh
cp "$t/tests/run_verifier.py" recalibration/
./gate.sh dev >dev.log &
./gate.sh fresh >fresh.log &
( for name in strong_competent_baseline decoupled_or_static nop; do ./run.sh "$name" dev "$name"; done ) >controls.log &
( for name in independent_baseline standalone_bypass; do ./run.sh "$name" dev "$name"; done ) >controls2.log &
( for agent in oracle nop; do
    harbor run -p "$t" -a "$agent" -o "$PWD/jobs" --job-name sql-bme311-$agent --force-build --delete -q >harbor-$agent.log 2>&1
done ) &
wait
