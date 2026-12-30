#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$(realpath ..)
task=$(basename "$A")
T=$(realpath ../../../tasks/"$task")
IMG=bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r2
name=$1
label=$2
src=$A/a-controls/$name
if [[ $name = oracle ]]; then src=$T/solution; fi
testsrc=$T/tests
if [[ $label = archived ]]; then testsrc=$(realpath ../../../easy-pool/"${task}__round-1"/tests); fi
docker run --rm --network none --memory 3072m --memory-swap 3072m --cpus 2 -v "$testsrc:/root/input:ro" -v "$src:/root/setup:ro" -e ALT="${3:-}" "$IMG" bash -ec '
mkdir -m 700 /tests /solution
cp -r /root/input/. /tests/
cp -r /root/setup/. /solution/
if [[ -n $ALT ]]; then sed -i "s/^MASTER_SEED = .*/MASTER_SEED = $ALT/" /tests/verify.py; fi
bash /solution/solve.sh
time bash /tests/test.sh >&2
cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
cat /logs/verifier/results.json' > "$label.json" 2> "$label.log"
cat "$label.log"
