#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
old=$(realpath "../../easy-pool/$(basename "$PWD")__round-0")
tr=$(python3 -c 'import json;print(json.load(open("HARBOR-SOL62M-R0.json"))["attempts"][0]["trial_dir"])')
name=sql-bme272-record-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --memory-swap 3g --name "$name" -v "$old/tests:/old:ro" -v "$tr/verifier/results.json:/recorded.json:ro" -v "$PWD/a-controls:/controls:ro" bmebench-a-bme-272-icra-advancing-dense-endoscopic-re:r1 bash -ec '
cp /old/trusted_pipeline/*.py /workspace/
cp /controls/r0_winner/*.py /workspace/
PYTHONPATH=/workspace:/old timeout -k 10 180 python3 -B /controls/check_recovery.py'
