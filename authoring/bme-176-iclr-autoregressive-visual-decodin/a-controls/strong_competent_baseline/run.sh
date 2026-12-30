#!/bin/bash
set -eu
/solution/solve.sh
cp /controls/strong_competent_baseline/likelihood.py inverse.py
cat /controls/strong_competent_baseline/inverse.py >> inverse.py
