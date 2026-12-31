#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/results.json

TMP_DIR="$(mktemp -d /tmp/psg-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

# Run independent hidden verifier cleanly; capture crashes/timeouts without crashing the grader
timeout --signal=TERM --kill-after=15 570 \
    python3 /tests/run_verifier.py >"${TMP_DIR}/verifier.stdout" 2>"${TMP_DIR}/verifier.stderr"
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    python3 - "${RC}" "${TMP_DIR}/verifier.stderr" <<'PYEOF'
import json, pathlib, sys
rc = int(sys.argv[1])
err_path = pathlib.Path(sys.argv[2])
stderr_tail = err_path.read_text(encoding="utf-8", errors="replace")[-2000:] if err_path.is_file() else ""
reason = "timeout" if rc == 124 else f"crash_exit_{rc}"
payload = {
    "reward": 0.0,
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"F0_integrity_contract_resources": {"total": 1, "pass": 0, "fail": 1}},
    "cases": [
        {
            "id": "verifier_execution_guard",
            "family": "F0_integrity_contract_resources",
            "status": "fail",
            "details": {"reason": reason, "exit_code": rc, "stderr_tail": stderr_tail},
        }
    ],
}
pathlib.Path("/logs/verifier/results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
pathlib.Path("/logs/verifier/reward.txt").write_text("0.0\n", encoding="utf-8")
PYEOF
fi

exit 0
