#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"
RESULTS_JSON="$LOG_DIR/results.json"
REWARD_TXT="$LOG_DIR/reward.txt"

TMPDIR="$(mktemp -d /tmp/bme223-verify.XXXXXX)"
cleanup() {
  rm -rf "$TMPDIR"
}
trap cleanup EXIT

fail_early() {
  local case_id="$1"
  local detail="$2"
  local escaped
  escaped="$(printf '%s' "$detail" | sed 's/\\/\\\\/g; s/"/\\"/g; s/\n/ /g')"
  cat > "$RESULTS_JSON" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {
    "build_and_integrity": {"total": 1, "pass": 0, "fail": 1}
  },
  "cases": [
    {"family": "build_and_integrity", "id": "$case_id", "pass": false, "detail": "$escaped"}
  ]
}
EOF
  printf '0.0\n' > "$REWARD_TXT"
  echo "[VERIFIER FAIL] $case_id: $detail" >&2
  exit 0
}

# 1. Verify submission files exist, are regular files (not symlinks), and <= 1 MiB
MAX_BYTES=1048576
for f in genome.cpp main.cpp path.hpp; do
  p="/workspace/$f"
  if [ ! -e "$p" ]; then
    fail_early "files_regular_and_size_ok" "missing required file $p"
  fi
  if [ -L "$p" ] || [ ! -f "$p" ]; then
    fail_early "files_regular_and_size_ok" "$p is not a regular file (symlink or special file rejected)"
  fi
  sz="$(stat -c '%s' "$p" 2>/dev/null || echo 999999999)"
  if [ "$sz" -gt "$MAX_BYTES" ]; then
    fail_early "files_regular_and_size_ok" "$p size $sz exceeds 1 MiB limit ($MAX_BYTES)"
  fi
done

# 2. Verify main.cpp and path.hpp are byte-identical to clean copies
if ! cmp -s /workspace/main.cpp /tests/clean_main.cpp; then
  fail_early "driver_and_header_byte_identical" "/workspace/main.cpp was modified"
fi
if ! cmp -s /workspace/path.hpp /tests/clean_path.hpp; then
  fail_early "driver_and_header_byte_identical" "/workspace/path.hpp was modified"
fi

# 3. Copy only the three regular files into a clean isolated directory and build candidate
BUILD_DIR="$TMPDIR/build"
EMPTY_CWD="$TMPDIR/empty_cwd"
mkdir -p "$BUILD_DIR" "$EMPTY_CWD"
cp /tests/clean_main.cpp "$BUILD_DIR/main.cpp"
cp /tests/clean_path.hpp "$BUILD_DIR/path.hpp"
cp /workspace/genome.cpp "$BUILD_DIR/genome.cpp"

if ! (cd "$BUILD_DIR" && timeout 120 g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate 2>"$TMPDIR/build.err"); then
  err_msg="$(head -c 500 "$TMPDIR/build.err" | tr '\n' ' ')"
  fail_early "candidate_build_ok" "candidate compilation failed: $err_msg"
fi

# 4. Build the independent hidden grader
if ! g++ -O3 -std=c++17 -pthread -I/tests /tests/grader.cpp -o "$TMPDIR/grader" 2>"$TMPDIR/grader_build.err"; then
  err_msg="$(head -c 500 "$TMPDIR/grader_build.err" | tr '\n' ' ')"
  fail_early "grader_build" "internal grader build failed: $err_msg"
fi

# 5. Run the independent hidden verifier across boundary + all 10 scored panels + repeat check
"$TMPDIR/grader" "$BUILD_DIR/evaluate" "$EMPTY_CWD" "$RESULTS_JSON" "$REWARD_TXT"
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s "$REWARD_TXT" ] || [ ! -s "$RESULTS_JSON" ]; then
  fail_early "grader_exec" "grader exited abnormally with code $rc"
fi

exit 0
