#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verify_work.XXXXXX)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
python3 "$SCRIPT_DIR/verify.py" --workspace /workspace --workdir "$TMP_WORK" --out-dir /logs/verifier
exit 0
