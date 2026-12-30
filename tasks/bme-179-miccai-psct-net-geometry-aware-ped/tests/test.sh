#!/usr/bin/env bash
set -u -o pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme179-verify.XXXXXX)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if ! (cd /workspace && sha256sum -c /opt/scanner.sha256 > "$TMP_DIR/sha.log" 2>&1); then
  cat > /logs/verifier/results.json <<'EOF'
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F00_scanner_integrity": {"pass": false, "passed": 0, "total": 1}},
  "cases": [{"id": "scanner_sha256_check", "family": "F00_scanner_integrity", "pass": false, "detail": "Scanner files modified or missing"}]
}
EOF
  printf "0.0\n" > /logs/verifier/reward.txt
  cat "$TMP_DIR/sha.log"
  exit 0
fi

set +e
python3 /tests/run_verifier.py
PY_RC=$?
set -e

if [ ! -s /logs/verifier/reward.txt ] || [ ! -s /logs/verifier/results.json ]; then
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F00_crash_guard": {"pass": false, "passed": 0, "total": 1}},
  "cases": [{"id": "candidate_crash_or_oom", "family": "F00_crash_guard", "pass": false, "detail": "Verifier exited with code ${PY_RC} before writing outputs"}]
}
EOF
  printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0
