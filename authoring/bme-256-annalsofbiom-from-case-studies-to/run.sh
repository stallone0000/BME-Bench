#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
tag="bmebench-a-$id:dev"
if [[ "$1" == build ]]; then
    docker build -t "$tag" "$t/environment"
    exit
fi
mode=$1
testdir=$t/tests
if [[ "$mode" == blind* ]]; then testdir="$a/blind"; fi
if [[ "$mode" == fresh* ]]; then
    testdir="$a/fresh"
fi
name="sql-bme256-$mode-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --network none --memory=3g --memory-swap=3g --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 -v "$testdir":/tests:ro -v "$a/a-controls":/controls:ro -v "$t/solution":/solution:ro "$tag" bash -euc '
case "$1" in
  nop) bash /controls/nop.sh ;;
  standalone_bypass) cp /controls/standalone_bypass.py /workspace/standalone.py ;;
  decoupled_or_static|strong_competent_baseline) cp /controls/"$1".py utils_registered.py ;;
  dev*|fresh*|blind*) bash /solution/solve.sh ;;
  *) exit 2 ;;
esac
python3 smoke.py
bash /tests/test.sh
echo "reward $(cat /logs/verifier/reward.txt)"
echo "peak $(cat /sys/fs/cgroup/memory.peak)"
' bash "$mode"
