#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORKDIR="$(mktemp -d /tmp/bme222_verify.XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORKDIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

set +e
python3 /tests/verify_bme222.py \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"pass":0,"fail":1,"ok":false}},"cases":[{"id":"verifier_crash","family":"harness","pass":false,"detail":"exit code %s"}]}\n' "${RC}" > /logs/verifier/results.json
    fi
fi

exit 0
