#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=$PWD
id=${PWD##*/}
T=$(realpath "../../tasks/$id")
IMG=bmebench-a-$id:r1
which=$1
log=$2
suite=${3:-dev}
extra=()
case $suite in
  r0) T=$(realpath "../../easy-pool/${id}__round-0"); extra=(-v "$T/environment:/original:ro");;
  dev) ;;
  *) extra=(-v "$A/r1/$suite.py:/tests/b_grader.py:ro");;
esac
entry=/controls/$which.sh
if [[ $which == oracle ]]; then entry=/solution/solve.sh; fi
dest=$A/r1/$log
mkdir -p "$dest"
name=bme190-a-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network=none --memory=3g --memory-swap=3g \
   -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" -v "$dest:/logs/verifier" "${extra[@]}" "$IMG" \
   bash -ec 'cd /workspace; if test -d /original; then cp -R /original/. .; fi; bash "$1"; python3 smoke.py; if test ! -d /original; then python3 /controls/check_geometry.py; fi; bash /tests/test.sh; echo "reward $(cat /logs/verifier/reward.txt)"; echo "memory_peak $(cat /sys/fs/cgroup/memory.peak)"' run "$entry" >"$dest/output.log" 2>&1
tail -n 3 "$dest/output.log"
