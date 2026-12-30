#!/usr/bin/env bash
set -u

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "${LOG_DIR}"
TMP_DIR="$(mktemp -d /tmp/bme185-verify.XXXXXX)"

cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export TMPDIR="${TMP_DIR}"

timeout -k 5 595 python3 /tests/verify.py --workspace /workspace --out-dir "${LOG_DIR}"
RC=$?

if [[ ! -f "${LOG_DIR}/reward.txt" || ! -f "${LOG_DIR}/results.json" ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1,"pass_all":false}},"cases":[{"family":"runtime","name":"verifier_exit","pass":false,"detail":"verify.py exited with code %d before writing results"}]}\n' "${RC}" > "${LOG_DIR}/results.json"
    printf '0.0\n' > "${LOG_DIR}/reward.txt"
fi

exit 0
