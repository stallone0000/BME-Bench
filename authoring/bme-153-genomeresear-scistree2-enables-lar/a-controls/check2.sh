#!/bin/bash
set -eu
c=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$(dirname "$c")")
root=$(cd "$c"/../../.. && pwd)
name="a153-r2-protocol-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=4g --name "$name" -e PYTHONDONTWRITEBYTECODE=1 \
 -v "$root/tasks/$id/tests:/tests:ro" -v "$c/protocol2.py:/check.py:ro" \
 "bmebench-a-$id:r2" bash -ec 'PYTHONPATH=/tests python3 /check.py' >"$c/logs/round2/protocol.log" 2>&1
cat "$c/logs/round2/protocol.log"
