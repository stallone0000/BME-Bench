#!/usr/bin/env bash
# Round 1 Control 4B: Strong competent global-EM atlas (fast C++ rSPR+reroot + paralog LRT + doublet detection,
# no per-cell ADO / Beta-Binomial / CNV) + Strong competent classical/myopic serial plasma monitor.
set -euo pipefail

bash /data/apply_control4b_global_fast_rspr.sh
cp /data/r1_strong_competent_monitor.py /workspace/clt_infer/monitor.py
