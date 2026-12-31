#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
cd "$(dirname "$(dirname "$a")")/tasks/$id"
d=$a/r2/$1
sha256sum -c "$d/frozen.sha256"
name=sql-294-r2-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g -v "$PWD:/task:ro" -v "$a/r2/audit.py:/audit.py:ro" -v "$d/validation:/panel:ro" -v "$d/fresh.seed:/fresh.seed:ro" "bmebench-a-$id:r2" python3 /audit.py
