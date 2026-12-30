#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
sed -i '/^def search/,$d' planning.py
cat /controls/strong_competent_baseline.py >> planning.py
