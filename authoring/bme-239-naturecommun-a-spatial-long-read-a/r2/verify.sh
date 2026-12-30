#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
t="$a/../../tasks/${a##*/}"
python3 -B replay_check.py |tee replay-proof.txt
/data/shared/envs/harbor-bench/bin/python3 -B audit.py |tee audit.log
/data/shared/envs/netbench-audit-scipy/bin/python3 -B check.py |tee check.log
(cd "$t" && sed -n '/^```$/,/^```$/p' "$a/PUBLIC-HANDOFF.md" |grep -E '^[0-9a-f]{64} ' |sha256sum -c -)
python3 -B report.py
