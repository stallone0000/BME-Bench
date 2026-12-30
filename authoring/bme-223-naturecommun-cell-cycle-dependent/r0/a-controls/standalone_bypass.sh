#!/bin/bash
set -eu
cd /workspace
{ cat /controls/standalone.inc; tail -n +2 /controls/common.inc; cat /controls/strong_competent_baseline.inc; } > external.cpp
g++ -std=c++17 -O3 external.cpp -o solver
./solver <smoke.txt
