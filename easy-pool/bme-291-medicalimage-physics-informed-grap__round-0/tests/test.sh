#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme291_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

chmod 755 "$TMP_DIR"
OUT_JSON="$TMP_DIR/eval_out.json"
touch "$OUT_JSON"
chmod 666 "$OUT_JSON"

# Step 1: Verify workspace file and prefix integrity as root before running candidate
INTEGRITY_JSON="$TMP_DIR/integrity.json"
python3 -B - "$INTEGRITY_JSON" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

ws = Path("/workspace")
out = Path(sys.argv[1])

EXPECTED_FULL = {
    "smoke.py": "b090471d72c794ebf50528727a8baf37998631146ec07b18f7a2c1879e731da3",
    "CONTRACT.md": "6978999c8f769a4637abf5123ee655d1adc3126fd95a713abd6e246939a126dd",
    "transforms/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}
EXPECTED_PREFIX = {
    "main.py": (1744, "ec0da93976892dd23ed64fac1b023485c1d808f96e18807467592f92839d08eb"),
    "transforms/fem.py": (1266, "af20e75de42b0d4d071d290ac8d749919176b4b33ccff2852bf2ba573ad66920"),
}

checks = []
for rel, want in EXPECTED_FULL.items():
    p = ws / rel
    if not p.is_file():
        checks.append({"name": f"intact_{rel}", "family": "integrity", "pass": False, "detail": "missing file"})
    else:
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        checks.append({"name": f"intact_{rel}", "family": "integrity", "pass": got == want, "detail": f"sha256_match={got == want}"})

for rel, (plen, want) in EXPECTED_PREFIX.items():
    p = ws / rel
    if not p.is_file():
        checks.append({"name": f"prefix_{rel}", "family": "integrity", "pass": False, "detail": "missing file"})
    else:
        raw = p.read_bytes()
        got = hashlib.sha256(raw[:plen]).hexdigest() if len(raw) >= plen else ""
        ok = len(raw) >= plen and got == want
        checks.append({"name": f"prefix_{rel}", "family": "integrity", "pass": ok, "detail": f"prefix_match={ok}"})

out.write_text(json.dumps({"checks": checks}), encoding="utf-8")
PY

# Make /tests unreadable by nobody if filesystem is writable (silently ignore if ro mount)
chmod 700 /tests 2>/dev/null || true

# Step 2: Execute hidden verifier in ONE fresh, unprivileged Python 3 process (-B, 1 BLAS thread)
RUNNER_RC=0
su -s /bin/sh nobody -c "env -i \
    PATH=/usr/local/bin:/usr/bin:/bin \
    HOME=/tmp \
    PYTHONPATH=/workspace \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES='' \
    timeout 580 python3 -B - '$OUT_JSON'" < /tests/run_verifier.py >"$TMP_DIR/runner.stdout" 2>"$TMP_DIR/runner.stderr" || RUNNER_RC=$?

# Step 3: Merge integrity + runner outputs into /logs/verifier/results.json and /logs/verifier/reward.txt
python3 -B - "$INTEGRITY_JSON" "$OUT_JSON" "$TMP_DIR/runner.stderr" "$RUNNER_RC" <<'PY'
import json
import sys
from pathlib import Path

integ_path = Path(sys.argv[1])
eval_path = Path(sys.argv[2])
stderr_path = Path(sys.argv[3])
rc = int(sys.argv[4])

integ_checks = json.loads(integ_path.read_text(encoding="utf-8"))["checks"]
stderr_txt = stderr_path.read_text(encoding="utf-8", errors="replace").strip() if stderr_path.is_file() else ""

eval_data = {}
if eval_path.is_file() and eval_path.stat().st_size > 0:
    try:
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception:
        eval_data = {}

checks = list(integ_checks)
if eval_data and "checks" in eval_data:
    checks.extend(eval_data["checks"])
else:
    checks.append({
        "name": "runner_completed",
        "family": "interface",
        "pass": False,
        "detail": f"runner_exit_code={rc} stderr={stderr_txt[:500]}",
    })

if rc != 0:
    checks.append({
        "name": "runner_exit_zero",
        "family": "interface",
        "pass": False,
        "detail": f"exit_code={rc} stderr={stderr_txt[:500]}",
    })

families = {}
for c in checks:
    fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if c["pass"]:
        fam["pass"] += 1
    else:
        fam["fail"] += 1

total = len(checks)
passed = sum(1 for c in checks if c["pass"])
failed = total - passed
all_ok = (total > 0 and failed == 0 and rc == 0 and len(eval_data.get("cases", [])) == 12)

results = {
    "counts": {"total": total, "pass": passed, "fail": failed},
    "reward": 1.0 if all_ok else 0.0,
    "elapsed_sec": eval_data.get("elapsed_sec", 0.0),
    "max_rss_mib": eval_data.get("max_rss_mib", 0.0),
    "families": families,
    "regime_means": eval_data.get("regime_means", {}),
    "cases": eval_data.get("cases", []),
    "checks": checks,
}
if stderr_txt:
    results["runner_stderr"] = stderr_txt[:2000]

Path("/logs/verifier/results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
Path("/logs/verifier/reward.txt").write_text("1.0\n" if all_ok else "0.0\n", encoding="utf-8")
PY
exit 0
