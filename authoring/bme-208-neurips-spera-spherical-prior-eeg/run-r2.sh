#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
mode=$1
suite=${2:-dev}
tests=$t/tests
case "$suite" in
 fresh*) tests=$a/fresh-r2;;
 dev*) ;;
 *) tests=$a/$suite;;
esac
out=$a/logs/r2/$suite-$mode
mkdir -p "$out"
name=sql-208-r2-$suite-$mode-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$out:/logs/verifier" bmebench-a-$id:r2 bash -ec '
if [[ $1 == physics ]]; then bash /solution/solve.sh; PYTHONPATH=/workspace:/tests python3 /controls/physics_r2.py; exit; fi
case $1 in
 oracle) bash /solution/solve.sh; python3 /workspace/smoke.py;;
 nop) :;;
 r1_winner) cp /controls/r1_winner/eeg/* eeg/;;
 *) bash /solution/solve.sh; bash "/controls/$1/install.sh";;
esac
start=$(date +%s)
bash /tests/test.sh
echo elapsed $(($(date +%s)-start))
cat /logs/verifier/reward.txt
' -- "$mode" >"$out/log" 2>&1
cat "$out/log"
