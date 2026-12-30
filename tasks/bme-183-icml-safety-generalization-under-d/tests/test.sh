#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_WORK="$(mktemp -d)"
chmod 700 "$TMPDIR_WORK"

cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_SO="$TMPDIR_WORK/sim_engine.so"
AST_JSON="$TMPDIR_WORK/ast.json"
SUITE_JSON="$TMPDIR_WORK/suite.json"

write_fatal() {
    local msg="$1"
    python3 - "$msg" <<'PY'
import json, sys
msg = sys.argv[1]
res = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"verifier_setup": {"total": 1, "pass": 0, "fail": 1}},
    "cases": [{"family": "verifier_setup", "name": "setup", "passed": False, "detail": msg}],
}
with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
    fh.write("0.0\n")
PY
    exit 0
}

# Verify flux.hpp before compiling sim_engine.cpp against it
FLUX_SHA="$(sha256sum /workspace/flux.hpp 2>/dev/null | awk '{print $1}')"
if [ "$FLUX_SHA" != "b46323103d067f6b4745425d5ff6a621a8055809a992654e9d2d4211ec7668a5" ]; then
    write_fatal "flux.hpp missing or modified (sha256=$FLUX_SHA)"
fi

if ! g++ -O3 -shared -fPIC -std=c++17 "$TESTS_DIR/sim_engine.cpp" -o "$SIM_SO" 2>"$TMPDIR_WORK/build.err"; then
    write_fatal "failed to compile sim_engine.cpp: $(head -c 300 "$TMPDIR_WORK/build.err")"
fi

# Run AST, integrity, live-path, isolation, determinism, and boundary checks
python3 "$TESTS_DIR/ast_and_invariants.py" "$SIM_SO" "$AST_JSON" || true

# Run full 12-regime 96-episode suite only if integrity checks passed
INTEGRITY_OK="$(python3 - "$AST_JSON" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = all(c["passed"] for c in d.get("cases", []) if c["family"] == "integrity_and_ast")
    print("1" if ok else "0")
except Exception:
    print("0")
PY
)"

if [ "$INTEGRITY_OK" = "1" ]; then
    python3 "$TESTS_DIR/evaluate_suite.py" "$SIM_SO" "$SUITE_JSON" || true
fi

# Merge results and emit /logs/verifier/results.json and /logs/verifier/reward.txt
python3 - "$AST_JSON" "$SUITE_JSON" <<'PY'
import json, os, sys

ast_path, suite_path = sys.argv[1], sys.argv[2]
cases = []
meta = {}

if os.path.isfile(ast_path):
    try:
        cases.extend(json.load(open(ast_path)).get("cases", []))
    except Exception as exc:
        cases.append({"family": "integrity_and_ast", "name": "parse_ast", "passed": False, "detail": str(exc)})
else:
    cases.append({"family": "integrity_and_ast", "name": "ast_runner", "passed": False, "detail": "ast_and_invariants produced no output"})

if os.path.isfile(suite_path):
    try:
        sdata = json.load(open(suite_path))
        cases.extend(sdata.get("cases", []))
        for k in ("pooled", "regime_summaries", "elapsed_sec", "peak_mib"):
            if k in sdata:
                meta[k] = sdata[k]
    except Exception as exc:
        cases.append({"family": "suite_runner", "name": "parse_suite", "passed": False, "detail": str(exc)})
else:
    cases.append({"family": "suite_runner", "name": "suite_execution", "passed": False, "detail": "suite skipped or failed to produce output"})

families = {}
for c in cases:
    fam = c["family"]
    f = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
    f["total"] += 1
    if c["passed"]:
        f["pass"] += 1
    else:
        f["fail"] += 1

total = len(cases)
passed = sum(1 for c in cases if c["passed"])
failed = total - passed
reward = "1.0\n" if (total > 0 and failed == 0) else "0.0\n"

out = {
    "counts": {"total": total, "pass": passed, "fail": failed},
    "families": families,
    "cases": cases,
}
out.update(meta)

with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
    fh.write(reward)
PY

exit 0
