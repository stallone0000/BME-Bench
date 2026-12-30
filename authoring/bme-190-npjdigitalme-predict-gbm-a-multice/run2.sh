#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
id=${PWD##*/}
T=$(realpath "../../tasks/$id")
IMG=bmebench-a-$id:r2
which=$1
log=$2
suite=${3:-dev}
extra=()
case $suite in
  original) T=$(realpath "../../easy-pool/${id}__round-1"); extra=(-v "$T/environment:/original:ro");;
  dev) ;;
  *) extra=(-v "$A/r2/$suite.py:/tests/b_grader.py:ro");;
esac
if [[ $which = r1_winner ]]; then extra+=(--cpuset-cpus=5-9,15-19); fi
entry=/controls/$which.sh
if [[ $which == check || $which == confirm_check || $which == extra ]]; then entry=/solution/solve.sh; fi
if [[ $which == oracle ]]; then entry=/solution/solve.sh; fi
dest=$A/r2/$log
mkdir -p "$dest"
name=bme190-a-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network=none --memory=3g --memory-swap=3g \
   -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" -v "$dest:/logs/verifier" "${extra[@]}" "$IMG" \
   bash -ec 'cd /workspace; if test -d /original; then cp -R /original/. .; fi; bash "$1"; python3 smoke.py; if test "$2" = patient; then exit; fi; if test "$2" = check || test "$2" = confirm_check || test "$2" = extra; then python3 -B /controls/round2_checks.py "$2"; exit; fi; bash /tests/test.sh; echo "reward $(cat /logs/verifier/reward.txt)"; echo "memory_peak $(cat /sys/fs/cgroup/memory.peak)"' run "$entry" "$which" >"$dest/output.log" 2>&1
tail -n 3 "$dest/output.log"
