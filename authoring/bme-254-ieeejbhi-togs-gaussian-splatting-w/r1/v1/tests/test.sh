#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_VERIFY="$(mktemp -d /tmp/bme254_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFY"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

if ! g++ -O3 -shared -fPIC -std=c++17 /tests/render_core.cpp -o "$TMPDIR_VERIFY/librender_core.so"; then
    cat > /logs/verifier/results.json <<'EOF'
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"setup": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "setup", "name": "compile_renderer", "passed": false, "detail": "failed to compile render_core.cpp"}]}
EOF
    echo "0.0" > /logs/verifier/reward.txt
    exit 0
fi

timeout -k 2 590 python3 /tests/verifier.py --lib "$TMPDIR_VERIFY/librender_core.so" --out-dir /logs/verifier
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts": {"total": 1, "pass": 0, "fail": 1}, "reward": 0.0, "families": {"runtime": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "runtime", "name": "verifier_exit", "passed": false, "detail": "verifier exited with code ${rc} without writing outputs"}]}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0
