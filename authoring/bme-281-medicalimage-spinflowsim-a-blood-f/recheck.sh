#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tag="bmebench-a-${PWD##*/}:dev"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name sql-281-compare --memory=3g --memory-swap=3g --network=none -v "$PWD/compare.py:/workspace/compare.py:ro" -v "$(realpath upstream-repo)/networks:/source/networks:ro" "$tag" python3 compare.py | tee repair/compare.log
bash repair/probe.sh | tee repair/probe.log
python3 audit.py
sha256sum -c repair/freeze.sha256
