#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
WORKDIR=$(mktemp -d)
cleanup() {
  rm -rf "$WORKDIR"
}
trap cleanup EXIT

RESULTS_JSON="/logs/verifier/results.json"
REWARD_TXT="/logs/verifier/reward.txt"

fail_early() {
  local check_id="$1"
  local detail="$2"
  local esc_detail
  esc_detail=$(printf '%s' "$detail" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' ')
  cat > "$RESULTS_JSON" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"submission": {"pass": 0, "fail": 1}},
  "cases": [
    {"id": "${check_id}", "family": "submission", "pass": false, "detail": "${esc_detail}"}
  ]
}
EOF
  printf '0.0\n' > "$REWARD_TXT"
  exit 0
}

# 1. Submission regular-file & size (<= 1 MiB) checks
MAX_BYTES=1048576
for fname in genome.cpp main.cpp path.hpp; do
  fpath="/workspace/${fname}"
  if [ ! -f "$fpath" ] || [ -L "$fpath" ]; then
    fail_early "file_regular_${fname}" "${fpath} is missing or not a regular file"
  fi
  fsize=$(stat -c '%s' "$fpath" 2>/dev/null || echo 999999999)
  if [ "$fsize" -gt "$MAX_BYTES" ]; then
    fail_early "file_size_${fname}" "${fpath} exceeds 1 MiB (${fsize} bytes)"
  fi
done

# 2. Anti-bypass integrity: main.cpp and path.hpp must be byte-identical to clean copies
if ! cmp -s /workspace/main.cpp /tests/clean_main.cpp; then
  fail_early "driver_integrity_main" "/workspace/main.cpp modified from reference"
fi
if ! cmp -s /workspace/path.hpp /tests/clean_path.hpp; then
  fail_early "driver_integrity_path" "/workspace/path.hpp modified from reference"
fi

# 3. Isolated candidate build (120s wall limit)
mkdir -p "$WORKDIR/cand" "$WORKDIR/run"
cp /workspace/main.cpp /workspace/path.hpp /workspace/genome.cpp "$WORKDIR/cand/"

if ! (cd "$WORKDIR/cand" && timeout 120 g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate) >"$WORKDIR/build.log" 2>&1; then
  msg=$(head -c 500 "$WORKDIR/build.log")
  fail_early "candidate_build" "g++ build failed or timed out: ${msg}"
fi

# 4. Build hidden grader
if ! g++ -O3 -std=c++17 -I/tests /tests/grader.cpp -o "$WORKDIR/grader" >"$WORKDIR/grader_build.log" 2>&1; then
  msg=$(head -c 500 "$WORKDIR/grader_build.log")
  fail_early "grader_build" "grader build failed: ${msg}"
fi

# 5. Execute grader across boundary + 6 scored panels + relay repeat
if ! "$WORKDIR/grader" "$WORKDIR/cand/evaluate" "$WORKDIR/run" "$RESULTS_JSON" "$REWARD_TXT" >"$WORKDIR/grader.log" 2>&1; then
  msg=$(head -c 500 "$WORKDIR/grader.log")
  fail_early "grader_exec" "grader execution failed: ${msg}"
fi

if [ ! -f "$REWARD_TXT" ]; then
  fail_early "missing_reward" "grader did not emit reward.txt"
fi
exit 0
