#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
w=$PWD
id=bme-158-miccai-digs-dynamic-cbct-reconstru
t=$(realpath "../../../tasks/$id")
name="bme158-r2-$1-$2"
out="$w/$1/$2"
mkdir -p "$out/logs/verifier"
test ! -f "$out/logs/verifier/reward.txt"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' HUP INT TERM
tests=${3:-$t/tests}
sha256sum "$tests"/*py "$tests"/test.sh "$t/solution/solve.sh" "$w/$1"/*sh > "$out/inputs.sha256"
find "$w/$1" -maxdepth 2 -type f -name '*.py' -print0 | xargs -0 -r sha256sum >> "$out/inputs.sha256"
docker image inspect --format '{{.Id}} {{.Architecture}}' "bmebench-a-$id:r2" > "$out/image.txt"
date -u > "$out/start.txt"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --gpus all --memory=4096m --network=none --name "$name" \
  -v "$out/logs:/logs" -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$w/$1:/control:ro" "bmebench-a-$id:r2" bash -ec 'bash /control/install.sh; if [[ "$1" == smoke ]]; then python3 scripts/check_smoke.py; else timeout 1800 bash /tests/test.sh; fi' _ "$2" > "$out/console.log" 2>&1
date -u > "$out/end.txt"
if [[ "$2" != smoke ]]; then cat "$out/logs/verifier/reward.txt"; fi
