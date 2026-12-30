#!/usr/bin/env bash
set -uo pipefail

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

LOG_DIR="${BME_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "${LOG_DIR}"

TMP_CLEANUP_DIR="$(mktemp -d /tmp/bme249_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_CLEANUP_DIR}" 2>/dev/null || true
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout -k 10 580 python3 -B "${SCRIPT_DIR}/verify_suite.py"
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f "${LOG_DIR}/results.json" ] || [ ! -f "${LOG_DIR}/reward.txt" ]; then
    python3 - "${LOG_DIR}" "${RC}" <<'PY'
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[1])
rc = int(sys.argv[2])
reason = "verifier_timeout_580s" if rc == 124 else f"verifier_exit_{rc}"
res = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
    "cases": [{"family": "verifier_runtime", "name": reason, "pass": False, "detail": f"exit_code={rc}", "metrics": {}}],
}
(out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n")
(out_dir / "reward.txt").write_text("0.0\n")
PY
fi

exit 0
