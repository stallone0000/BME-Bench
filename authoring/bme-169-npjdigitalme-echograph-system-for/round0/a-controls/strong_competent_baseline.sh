#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^def refine/,$d' decoder.py
cat /controls/strong_competent_baseline.py >> decoder.py
