#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=/data/shared/benchmarks/bme-bench/tasks/bme-134-ieeetmi-from-slice-to-sequence-aut
image=bmebench-b-${t##*/}:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
mkdir -p ablation
docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/ablation:/logs" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "$image" bash -ec 'bash /solution/solve.sh; sed -i "s/^    smoothed = .*/    smoothed = center/" evaluation_hook.py; /tests/test.sh'
