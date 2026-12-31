#!/bin/bash
set -eu
cd "$(dirname "$0")"
name=sql-bme158-parity
trap 'docker stop "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --gpus all --memory=4096m --network=none -v "$PWD/cross.py:/tmp/parity.py:ro" -v "$PWD/pilot/run_verifier.py:/tmp/run_verifier.py:ro" -v "$PWD/ctrl6/r3_denoised_panel.py:/workspace/cbct4d/panel.py:ro" -v "$PWD/../r3/trial-tests/phantom_sim.py:/tmp/original.py:ro" -v "$PWD/ortho.py:/tmp/phantom_sim.py:ro" bmebench-a-bme-158-miccai-digs-dynamic-cbct-reconstru:dev python3 /tmp/parity.py
