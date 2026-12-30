#!/bin/bash
set -eu
c=$(cd "$(dirname "$0")"/.. && pwd)
id=$(basename "$(dirname "$c")")
root=$(cd "$c"/../../.. && pwd)
name="a153-r2-pilot-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=4g --name "$name" -e PYTHONDONTWRITEBYTECODE=1 \
 -v "$root/tasks/$id/tests:/tests:ro" -v "$c/logs/round2/pilot2:/bank:ro" -v "$c/pilot2/eval.py:/run_eval.py:ro" -v "$c/$1:/model:ro" \
 "bmebench-a-$id:r2" bash -ec "PYTHONPATH=/workspace:/tests:/model OPENBLAS_NUM_THREADS=1 python3 /run_eval.py" >"$c/logs/round2/$1-pilot.log" 2>&1
tail -6 "$c/logs/round2/$1-pilot.log"
