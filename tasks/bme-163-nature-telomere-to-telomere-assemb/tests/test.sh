#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WRAP="$(mktemp -d /tmp/bme163_test_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WRAP}"
}
trap cleanup EXIT

if ! python3 /tests/run_verifier.py; then
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        cat <<'EOF' > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F0_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "runner_crash", "family": "F0_crash", "pass": false, "detail": "run_verifier.py exited non-zero"}]
}
EOF
    fi
fi

exit 0
