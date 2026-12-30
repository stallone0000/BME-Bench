#!/usr/bin/env bash
set -u

LOG_DIR="/logs/verifier"
RESULTS_JSON="${LOG_DIR}/results.json"
REWARD_TXT="${LOG_DIR}/reward.txt"
mkdir -p "${LOG_DIR}"

TMP_DIR="$(mktemp -d /tmp/bme223_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

fail_early() {
    local code="$1"
    local msg="$2"
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 14, "pass": 0, "fail": 14},
  "overall_pass": false,
  "error": "${code}",
  "message": "${msg}",
  "families": {
    "F0_submission_integrity_and_build": {"pass": false, "error": "${code}"}
  },
  "cases": [
    {"name": "submission_integrity_and_build", "family": "F0_submission_integrity_and_build", "pass": false, "error": "${code}"}
  ]
}
EOF
    printf "0.0\n" > "${REWARD_TXT}"
    echo "FAIL (${code}): ${msg}" >&2
    exit 0
}

# 1. Verify submission files are regular files (no symlinks) and <= 1 MiB
MAX_BYTES=1048576
for fname in genome.cpp main.cpp path.hpp; do
    fpath="/workspace/${fname}"
    if [ ! -f "${fpath}" ] || [ -L "${fpath}" ]; then
        fail_early "missing_or_symlink_${fname}" "Required regular file /workspace/${fname} is missing or is a symlink"
    fi
    fsize="$(stat -c %s "${fpath}")"
    if [ "${fsize}" -gt "${MAX_BYTES}" ]; then
        fail_early "file_too_large_${fname}" "/workspace/${fname} exceeds 1 MiB (${fsize} bytes)"
    fi
done

# 2. Verify main.cpp and path.hpp are byte-identical to clean copies
if ! cmp -s /workspace/main.cpp /tests/clean_main.cpp; then
    fail_early "modified_main_cpp" "/workspace/main.cpp is not byte-identical to the clean driver"
fi
if ! cmp -s /workspace/path.hpp /tests/clean_path.hpp; then
    fail_early "modified_path_hpp" "/workspace/path.hpp is not byte-identical to the clean header"
fi

# 3. Copy only the three regular files to a clean directory and compile candidate
BUILD_DIR="${TMP_DIR}/build"
WORK_DIR="${TMP_DIR}/work"
mkdir -p "${BUILD_DIR}" "${WORK_DIR}"
cp /tests/clean_main.cpp "${BUILD_DIR}/main.cpp"
cp /tests/clean_path.hpp "${BUILD_DIR}/path.hpp"
cp /workspace/genome.cpp "${BUILD_DIR}/genome.cpp"

if ! (cd "${BUILD_DIR}" && g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate) 2>"${TMP_DIR}/compile.err"; then
    cat "${TMP_DIR}/compile.err" >&2
    fail_early "candidate_compile_failed" "Failed to compile main.cpp + genome.cpp with g++ -O3 -std=c++17"
fi

# 4. Compile independent hidden verifier engine
if ! g++ -O3 -std=c++17 -I/tests /tests/verify_engine.cpp -o "${TMP_DIR}/verify_engine" 2>"${TMP_DIR}/vcompile.err"; then
    cat "${TMP_DIR}/vcompile.err" >&2
    fail_early "verifier_compile_failed" "Internal verifier engine failed to compile"
fi

# 5. Execute all 12 hidden panels (480 calls each) + pooled SLA + determinism check
if ! "${TMP_DIR}/verify_engine" "${BUILD_DIR}/evaluate" "${WORK_DIR}" "${RESULTS_JSON}" "${REWARD_TXT}" 480; then
    if [ ! -f "${REWARD_TXT}" ]; then
        fail_early "verifier_runtime_error" "Verifier engine exited abnormally"
    fi
fi

exit 0
