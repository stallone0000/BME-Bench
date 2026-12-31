#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMPDIR_VERIF="$(mktemp -d /tmp/bme308_verif.XXXXXX)"

cleanup() {
    rm -rf "$TMPDIR_VERIF"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py \
    --workspace /workspace \
    --out-dir /logs/verifier \
    --tmp-dir "$TMPDIR_VERIF"
RC=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    echo "{\"counts\": {\"total\": 1, \"pass\": 0, \"fail\": 1}, \"families\": {\"crash\": {\"total\": 1, \"pass\": 0, \"fail\": 1}}, \"cases\": [{\"family\": \"crash\", \"name\": \"verifier_runner\", \"status\": \"fail\", \"detail\": {\"rc\": $RC}}]}" > /logs/verifier/results.json
fi

exit 0
