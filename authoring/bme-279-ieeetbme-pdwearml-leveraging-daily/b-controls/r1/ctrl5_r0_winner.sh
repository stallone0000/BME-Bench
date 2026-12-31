#!/usr/bin/env bash
set -euo pipefail
# Control 5: Archived Round 0 winning strategy (gpt-6.2-sol medium)
cp /r0_winner/utils_watch.py /workspace/utils_watch.py
cp /r0_winner/activity_combination_loader.py /workspace/activity_combination_loader.py
exec /tests/test.sh
