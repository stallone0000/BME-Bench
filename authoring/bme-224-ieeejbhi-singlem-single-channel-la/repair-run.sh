#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
kind=$1
suite=$2
label=$3
dest=$PWD/results/repair
mkdir -p "$dest"
name="sql-a224-$label-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
tests=$PWD/stress
case "$suite" in
    blind) tests=$t/tests ;;
    dev) seed=17685 ;;
    fresh) seed=$(cat repair-seed) ;;
    boundary) ;;
    *) exit 2 ;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --gpus all --network none --memory=3g --memory-swap=3g --name "$name" \
 -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" \
 -v "$dest:/record" -v "$PWD/stress:/stress:ro" -e SUITE_SEED="${seed:-}" "bmebench-a-$id:dev" bash -ec '
 if [[ $1 == oracle ]]; then /solution/solve.sh
 else bash /controls/"$1".sh; fi
 if [[ $2 == boundary ]]; then
    python3 smoke.py
    PYTHONPATH=/workspace python3 /stress/boundary.py
 else
    bash /tests/test.sh
    echo reward $(cat /logs/verifier/reward.txt)
    if [[ $2 == blind ]]; then cp /logs/verifier/results.json "/record/$3.json"; fi
 fi
 echo cgroup_peak $(cat /sys/fs/cgroup/memory.peak)' -- "$kind" "$suite" "$label" 2>&1 | tee "$dest/$label.log"
