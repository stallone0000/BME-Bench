#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
WORKDIR_TMP="$(mktemp -d /tmp/bme_verify.XXXXXX)"

cleanup() {
    rm -rf "${WORKDIR_TMP}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Copy only the minimal unprivileged worker script into a world-readable temp path.
cp /tests/worker.py "${WORKDIR_TMP}/worker.py"
chmod 755 "${WORKDIR_TMP}"
chmod 644 "${WORKDIR_TMP}/worker.py"

# Protect hidden verifier files from unprivileged worker when /tests is container-local.
if ! mountpoint -q /tests 2>/dev/null; then
    chmod 700 /tests || true
fi

python3 /tests/verifier.py --worker "${WORKDIR_TMP}/worker.py" --out-dir /logs/verifier
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [[ ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_crash","family":"fatal","passed":false,"detail":"verifier exited with code %d without writing results.json"}]}\n' "${RC}" > /logs/verifier/results.json
fi

exit 0
