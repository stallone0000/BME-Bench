#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t=$(cd "$a/../../tasks/$(basename "$a")" && pwd)
docker run --network none --rm --memory=2700m --cpus=2 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/code:/suite -v "$a":/out -v "$t/environment":/code:ro -v "$a/development/calibration":/suite:ro bmebench-base-neuro-signal:arm64 python3 /out/train.py
