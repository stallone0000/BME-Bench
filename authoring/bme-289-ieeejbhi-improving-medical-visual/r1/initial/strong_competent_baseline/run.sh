#!/bin/bash
set -eu
bash /solution/solve.sh
cat /controls/strong_competent_baseline/matched.py >> /workspace/encoder.py
