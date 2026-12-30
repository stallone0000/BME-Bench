#!/bin/bash
set -euo pipefail
cd /workspace
cp /solution/{caller,umi_filtering}.py .
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared /solution/infer.cpp -o infer.so
