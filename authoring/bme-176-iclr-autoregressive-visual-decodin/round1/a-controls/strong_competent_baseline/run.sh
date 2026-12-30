#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^def candidates/,$d' inverse.py
cat /controls/strong_competent_baseline/inverse.py >> inverse.py
