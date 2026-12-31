#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../review.py
python3 compare_archive.py
python3 verify.py
bash confirm.sh
for ctrl in r0_winner strong_competent_baseline shared_geometry decoupled_or_static standalone_bypass nop; do
    cp "$ctrl.log" "../a-controls/$ctrl/docker.log"
done
python3 report.py
