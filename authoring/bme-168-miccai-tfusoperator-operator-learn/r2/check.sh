#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
T=$(realpath ../../../tasks/bme-168-miccai-tfusoperator-operator-learn)
docker run --rm --network none --cpus 2 --memory 3072m --memory-swap 3072m -v "$T/tests/verify.py:/root/verify.py:ro" -v "$T/solution/inverse.py:/root/inverse.py:ro" -v "$PWD/bench_checks.py:/root/bench_checks.py:ro" bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r2 python3 /root/bench_checks.py
