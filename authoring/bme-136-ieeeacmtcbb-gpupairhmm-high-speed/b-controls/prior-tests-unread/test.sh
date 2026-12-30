#!/bin/bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
here=$(dirname "$(realpath "$0")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
python3 -I "$here/grade.py" sources
nvcc -std=c++17 -O3 -arch=sm_121 --extended-lambda main.cu -o engine
g++ -std=c++17 -O3 -I. "$here/audit.cpp" -o audit
python3 -I "$here/panels.py" input 521047
(ulimit -f 900000; timeout 120 ./engine input result)
./audit input result > counts
echo 'All CUDA boundaries and joined answers verified'
python3 -I "$here/grade.py" grade
echo 1.0 > /logs/verifier/reward.txt
