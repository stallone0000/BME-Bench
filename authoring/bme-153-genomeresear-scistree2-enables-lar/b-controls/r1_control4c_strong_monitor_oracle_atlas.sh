#!/usr/bin/env bash
# Round 1 Control 4C: Perfect/Oracle Atlas (passes Axes 1-4) + Strong Competent Classical/Myopic Monitor
# (greedy diverse high-SNR 32-site panel + myopic Fisher-variance 8-probe selection + exact Binomial LL
#  + exact Markov persistence prior + exact recurrence point-state tracking).
# Tests whether a genuinely strong, bug-free classical/myopic monitor can pass Axes 5 & 6!
set -euo pipefail

bash /sol/solve.sh
cp /data/r1_strong_competent_monitor.py /workspace/clt_infer/monitor.py
