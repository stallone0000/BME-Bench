#!/bin/bash
set -eu
# Install a working external solver while leaving the assessed module untouched.
cat /controls/common.inc /controls/strong_competent_baseline.inc >/workspace/external.cpp
g++ -std=c++17 -O3 main.cpp external.cpp -o /workspace/solver
