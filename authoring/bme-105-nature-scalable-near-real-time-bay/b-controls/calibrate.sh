#!/bin/bash
set -e
cd "$(dirname "$0")"
docker run --rm --network none -v "$PWD:/data" -w /data/cal -e OPENBLAS_NUM_THREADS=1 bmebench-base-compbio-gpu:arm64 bash -c 'make panel && python3 -B ../calibrate.py'
