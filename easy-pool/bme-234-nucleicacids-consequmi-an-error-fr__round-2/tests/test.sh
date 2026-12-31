#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_VERIFY="$(mktemp -d /tmp/bmebench_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFY"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

if ! g++ -O3 -std=c++17 -shared -fPIC /tests/ref_lev.cpp -o "$TMPDIR_VERIFY/libref_lev.so" 2>"$TMPDIR_VERIFY/compile.err"; then
    cat "$TMPDIR_VERIFY/compile.err" >&2
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"family":"setup","name":"compile_ref_lev","passed":false,"detail":"g++ failed"}]}\n' > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
    exit 0
fi

python3 /tests/verify.py \
    --workspace /workspace \
    --tiles /tests/tiles.npz \
    --lev-lib "$TMPDIR_VERIFY/libref_lev.so" \
    --results /logs/verifier/results.json \
    --reward /logs/verifier/reward.txt || true

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"family":"setup","name":"verifier_exit","passed":false,"detail":"verifier exited without writing reward"}]}\n' > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0
