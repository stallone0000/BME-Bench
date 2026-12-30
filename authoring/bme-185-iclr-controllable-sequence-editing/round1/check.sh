#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t=$(cd "$a/../../tasks/$id" && pwd)
mode=$1
suite=$2
suffix=$3
name="a185-r1-$$-$RANDOM"
tag=bmebench-a-$id:r1
prefix=$a/runs/$mode-$suite-$suffix
cleanup_container(){ docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup_container EXIT
trap 'exit 130' INT TERM HUP
seed=$(cat "$a/$suite.seed")
timeout 650 docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$a/a-controls:/controls:ro" \
 "$tag" bash -euc '
 if [ "$1" = oracle ]; then bash /solution/solve.sh; else bash -e "/controls/$1.sh"; fi
 if [ "$3" = smoke ]; then python3 smoke.py; exit; fi
 start=$(date +%s%N)
 bash /tests/test.sh "$2"
 end=$(date +%s%N)
 cat /logs/verifier/results.json
 echo
 echo reward=$(cat /logs/verifier/reward.txt)
 echo peak=$(cat /sys/fs/cgroup/memory.peak)
 echo elapsed_ns=$((end-start))
 ' check "$mode" "$seed" "$suffix" 2>&1 | tee "$prefix.log"
