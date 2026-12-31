#!/usr/bin/env bash
set -u

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme215-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"
export VERIFIER_LOG_DIR="${LOG_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout --signal=TERM --kill-after=15 1480s python3 "${SCRIPT_DIR}/run_verifier.py"
RC=$?
set -e

if [ ! -f "${LOG_DIR}/reward.txt" ] || [ ! -f "${LOG_DIR}/results.json" ]; then
    printf '0.0\n' > "${LOG_DIR}/reward.txt"
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1,"ok":false}},"cases":[{"family":"verifier_runtime","name":"worker_exit","pass":false,"detail":"worker exited with code %d without writing outputs"}]}\n' "${RC}" > "${LOG_DIR}/results.json"
fi

exit 0
