#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
img=bmebench-a-$id:dev
cd "$a"
mode=$1
log=$2
seed=${3:-28471}
mkdir -p logs
# Override only the suite key in a private verifier copy for independent replication.
extra=()
if [[ $seed != 28471 ]]; then
    sed "s/^KEY=.*/KEY=$seed/" "$t/tests/verify.py" > "logs/$log.py"
    extra=(-v "$a/logs/$log.py:/tests/verify.py:ro")
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --network none --memory=3g --memory-swap=3g --name "sql-336-$log" \
    -v "$a/a-controls:/controls:ro" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "${extra[@]}" "$img" sh -ec '
    case "$1" in
        oracle) sh /solution/solve.sh ;;
        nop|standalone_bypass) sh /controls/$1.sh ;;
        *) cp "/controls/$1.py" /workspace/preprocess_reg.py ;;
    esac
    sh /tests/test.sh
    printf "reward " ; cat /logs/verifier/reward.txt
    printf "peak " ; cat /sys/fs/cgroup/memory.peak
' sh "$mode" 2>&1 | tee "logs/$log.txt"
