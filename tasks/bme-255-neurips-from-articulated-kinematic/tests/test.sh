#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

cleanup() {
    # Ensure /tests permissions are sane on exit and remove any stray worker temp dirs
    chmod 755 /tests 2>/dev/null || true
    rm -rf /tmp/bme_worker_* 2>/dev/null || true
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"F0_harness":{"pass":0,"fail":1,"passed":false}},"cases":[{"family":"F0_harness","name":"verifier_exit","passed":false,"detail":"verifier exited without writing results"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

# Hide /tests from the unprivileged nobody worker during verification
chmod 700 /tests 2>/dev/null || true

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

python3 -u /tests/run_verifier.py
rc=$?
exit 0
