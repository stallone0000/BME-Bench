#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=bme-318-medicalimage-a-latent-ode-approach
t="$(realpath "../../tasks/$id")"
name=sql-bme318-audit-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
python3 source_audit.py
git -c safe.directory="$(realpath upstream-repo)" -C upstream-repo rev-parse HEAD
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$t/tests:/tests:ro" -v "$PWD/r1/audit.py:/audit.py:ro" bmebench-a-$id:r1 python3 /audit.py
