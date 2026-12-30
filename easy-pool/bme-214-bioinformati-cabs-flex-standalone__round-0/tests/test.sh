#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"
RESULTS_PATH="$LOG_DIR/results.json"
REWARD_PATH="$LOG_DIR/reward.txt"

STAGE_DIR="$(mktemp -d /tmp/verify_stage.XXXXXX)"
cleanup() {
    rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

for mod in pipeline.py utils.py cmap.py cluster.py trajectory.py; do
    if [ -f "/workspace/$mod" ]; then
        cp -p "/workspace/$mod" "$STAGE_DIR/$mod"
    fi
done

python3 /tests/verify_suite.py \
    --stage-dir "$STAGE_DIR" \
    --results "$RESULTS_PATH" \
    --reward "$REWARD_PATH"
RC=$?

if [ ! -s "$REWARD_PATH" ]; then
    echo "0.0" > "$REWARD_PATH"
fi
if [ ! -s "$RESULTS_PATH" ]; then
    cat > "$RESULTS_PATH" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_crash", "family": "grader_runtime", "passed": false, "detail": "verify_suite exited with code $RC without writing results"}]
}
EOF
fi

exit 0
