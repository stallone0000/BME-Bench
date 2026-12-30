#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt

TMPDIR_VERIF="$(mktemp -d /tmp/bme_verif_XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIF"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

g++ -O3 -std=c++17 -shared -fPIC /tests/exact_dp.cpp -o "$TMPDIR_VERIF/exact_dp.so"

python3 /tests/grade.py \
    --tmp-dir "$TMPDIR_VERIF" \
    --out-dir /logs/verifier \
    --dp-so "$TMPDIR_VERIF/exact_dp.so"
