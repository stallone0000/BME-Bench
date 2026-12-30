#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme235_verify.XXXXXX)"
cleanup() {
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

TMP_IN="$TMP_WORK/in"
TMP_OUT="$TMP_WORK/out"
mkdir -p "$TMP_IN" "$TMP_OUT"

EXPECTED_ENGINE_SHA="6c92c496c230b1115509b1669ca0baf70a412305670d9cad0e42b8822b46bcb2"
if [ -f /workspace/engine.R ]; then
  ACTUAL_ENGINE_SHA="$(sha256sum /workspace/engine.R | awk '{print $1}')"
else
  ACTUAL_ENGINE_SHA="MISSING"
fi

# 1. Generate fresh hidden input panels (zero ground truth on disk!)
Rscript --vanilla /tests/gen_inputs.R "$TMP_IN"

# 2. Run isolated candidate worker with exact wall-time and peak RSS measurement via Python resource.getrusage
META_FILE="$TMP_WORK/worker_meta.txt"
python3 - "$TMP_IN" "$TMP_OUT" "$META_FILE" <<'PY'
import resource, subprocess, sys, time

in_dir, out_dir, meta_file = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.monotonic()
rc = 0
try:
    p = subprocess.run(
        ["Rscript", "--vanilla", "/tests/worker.R", in_dir, out_dir, "8"],
        timeout=490.0,
    )
    rc = p.returncode
except subprocess.TimeoutExpired:
    rc = 124
wall = time.monotonic() - t0
# On Linux, ru_maxrss is in KiB
rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
with open(meta_file, "w") as f:
    f.write(f"{wall:.4f} {rss_kib} {rc}\n")
PY

read -r WORKER_WALL WORKER_RSS_KIB WORKER_RC < "$META_FILE"

# 3. Run fresh second worker on 16 reversed-order replay systems
REPLAY_OUT="$TMP_OUT/replay_pred.rds"
if [ "$WORKER_RC" -eq 0 ]; then
  timeout -k 5 60 Rscript --vanilla /tests/replay_worker.R "$TMP_IN/replay.rds" "$REPLAY_OUT" || true
fi

# 4. Run independent post-worker grader (recomputes eligibility, regenerates truth, emits results.json & reward.txt)
Rscript --vanilla /tests/grade.R \
  "$TMP_IN" "$TMP_OUT" "$REPLAY_OUT" \
  "$WORKER_WALL" "$WORKER_RSS_KIB" "$WORKER_RC" \
  "$ACTUAL_ENGINE_SHA" "$EXPECTED_ENGINE_SHA"
GRADE_RC=$?

if [ "$GRADE_RC" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ]; then
  printf '0.0\n' > /logs/verifier/reward.txt
  printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1, "status": "fail"}}, "cases": [{"id": "grader_runtime", "family": "grader_error", "pass": false, "detail": "grade.R exited with code %d"}]}\n' "$GRADE_RC" > /logs/verifier/results.json
fi

# Pretty-print and validate results.json
python3 -m json.tool /logs/verifier/results.json > "$TMP_WORK/results_pretty.json" 2>/dev/null && mv "$TMP_WORK/results_pretty.json" /logs/verifier/results.json || true

exit 0
