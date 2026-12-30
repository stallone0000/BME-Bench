#!/bin/bash
set -eu
name=${1:-oracle}
seed=${2:-72819513}
src=$A/a-controls/$name
if [[ $name = oracle ]]; then src="$T/solution"; fi
docker run --rm --network none --memory 2800m --memory-swap 2800m --cpus 2 -v "$T/tests:/input:ro" -v "$src:/setup:ro" -e SEED="$seed" "$IMG" bash -ec '
mkdir -m 700 /tests /solution
cp /input/* /tests/
cp /setup/* /solution/
sed -i "s/^SEED=.*/SEED=$SEED/" /tests/grade.py
bash /solution/solve.sh
time bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak || true'
