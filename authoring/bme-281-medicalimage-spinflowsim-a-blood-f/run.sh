#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
id=${A##*/}
T=$(realpath "../../tasks/$id")
mode=${1:-oracle}
suite=${2:-dev}
label=${3:-$mode-$suite}
case "$mode" in
oracle) mount="$T/solution:/solution:ro"; entry=/solution/solve.sh ;;
*) mount="$A/a-controls:/controls:ro"; entry=/controls/$mode.sh ;;
esac
extra=()
case "$suite" in
dev) ;;
fresh|stress|holdout) extra+=(-v "$A/repair/$suite-verifier.py:/input/verifier.py:ro") ;;
*) exit 2 ;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "sql-281-$label" --memory=3g --memory-swap=3g --network=none -v "$T/tests:/input:ro" -v "$mount" "${extra[@]}" "bmebench-a-$id:dev" bash -ec '
    bash "$1" >&2
    python3 smoke.py >&2
    cp -r /input /tests
    bash /tests/test.sh
    cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak
    cat /logs/verifier/results.json
' bash "$entry" > "repair/$label.log"
sed -n '1,7p;/headroom=/p;/total_verify_sec/p' "repair/$label.log"
