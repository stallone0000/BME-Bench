#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_VER="$(mktemp -d /tmp/bmebench_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMPDIR_VER}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

# Compile exact Held-Karp DP engine into temp directory
if ! gcc -O3 -Wall -Wextra -shared -fPIC /tests/dp_exact.c -o "${TMPDIR_VER}/libdp_exact.so" -lm; then
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_setup":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"compile_dp","family":"verifier_setup","pass":false,"detail":"failed to compile dp_exact.c"}]}' > /logs/verifier/results.json
    echo "0.0" > /logs/verifier/reward.txt
    exit 0
fi

python3 -I -c '
import sys
sys.path.insert(0, "/tests")
import verify_main
sys.argv = ["verify_main.py", sys.argv[1]]
verify_main.main()
' "${TMPDIR_VER}/libdp_exact.so"
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"verifier_crash","family":"verifier_runtime","pass":false,"detail":"verifier exited with rc='"${RC}"' without writing outputs"}]}' > /logs/verifier/results.json
    echo "0.0" > /logs/verifier/reward.txt
fi
exit 0
