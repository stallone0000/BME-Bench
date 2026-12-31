#!/bin/bash
set -eu
bash /solution/solve.sh
cp /controls/strong_competent_baseline.py /workspace/
echo 'from strong_competent_baseline import reconstruct' >> /workspace/planning.py
python3 smoke.py
