#!/usr/bin/env bash
# Round 1 Control 5: Round 0 Winning Strategy Upper Bound (Full R0/Oracle Atlas + Untouched Starter Monitor)
# Proves that a Round 0 1.0 winning strategy (which had no serial plasma monitor) fails 0.0 in Round 1.
set -euo pipefail

cp /workspace/clt_infer/monitor.py /tmp/starter_monitor.py
bash /sol/solve.sh
cp /tmp/starter_monitor.py /workspace/clt_infer/monitor.py
rm -f /tmp/starter_monitor.py
