#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORKDIR="$(mktemp -d /tmp/bme_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORKDIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORKDIR}"

cd /workspace

if ! python3 /tests/run_verifier.py; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","name":"verifier_exit","passed":false,"detail":"non-zero verifier exit"}]}\n' > /logs/verifier/results.json
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
fi

if [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0
