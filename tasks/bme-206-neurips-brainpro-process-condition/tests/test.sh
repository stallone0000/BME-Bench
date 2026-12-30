#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export VERIFIER_LOG_DIR="/logs/verifier"

mkdir -p "${VERIFIER_LOG_DIR}"

TMP_WORK="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
timeout --signal=TERM --kill-after=10 580 python3 -u "${SCRIPT_DIR}/grade.py"
RC=$?
set -e

if [ "${RC}" -eq 124 ] || [ "${RC}" -eq 137 ] || [ ! -f "${VERIFIER_LOG_DIR}/reward.txt" ] || [ ! -f "${VERIFIER_LOG_DIR}/results.json" ]; then
    python3 - "${VERIFIER_LOG_DIR}" "${RC}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rc = int(sys.argv[2])
reason = "verifier wall-clock timeout (580s)" if rc in (124, 137) else f"grader exited unexpectedly (rc={rc})"
report = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "reward": 0.0,
    "families": {"grader_guard": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
    "cases": [{"family": "grader_guard", "name": "execution_guard", "passed": False, "detail": reason}],
}
(out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
(out / "reward.txt").write_text("0.0\n", encoding="utf-8")
PY
fi

exit 0
