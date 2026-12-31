#!/usr/bin/env bash
# Usage: run_control.sh <control_dir_name>   (runs frozen tests/ against a control workspace)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TASK=/data/shared/benchmarks/bme-bench/tasks/bme-313-medicalimage-personalized-predicti
NAME="$1"
WS="$(mktemp -d /tmp/b313ws.XXXXXX)"
LOG="$HERE/logs/$NAME"
rm -rf "$LOG"; mkdir -p "$LOG"
cp -a "$HERE/$NAME/." "$WS/"
chmod -R a+rwX "$WS" "$LOG"
CN="b313-ctl-$NAME-$$"
trap 'docker rm -f "$CN" >/dev/null 2>&1 || true; rm -rf "$WS"' EXIT
start=$(date +%s.%N)
timeout 700 docker run --rm --name "$CN" --cpus=2 --memory=4g \
  -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --network none \
  -v "$WS":/workspace -v "$TASK/tests":/tests:ro -v "$LOG":/logs/verifier \
  bmebench-b-bme-313-medicalimage-personalized-predicti:verify bash /tests/test.sh || true
end=$(date +%s.%N)
echo "control=$NAME reward=$(cat "$LOG/reward.txt") wall=$(echo "$end - $start" | bc)"
python3 - "$LOG/results.json" <<'EOF'
import json,sys
r=json.load(open(sys.argv[1]))
print("counts",r["counts"],"wall",r.get("wall_sec"))
s=r.get("summary",{})
print("pooled",s.get("pooled_means"),"\nratios",s.get("pooled_ratios"),"\nmaxgroup",s.get("max_group_ratio"),s.get("worst_group_check"))
for c in r["cases"]:
    if not c["passed"]: print("FAIL",c["family"],c["name"],c["detail"][:160])
EOF
