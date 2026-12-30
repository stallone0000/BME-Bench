#!/bin/bash
set -eu
cd /workspace
cp /controls/r1_winner/{run_small_filtering.py,utils.py,family_posterior.cpp} .
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -shared -fPIC family_posterior.cpp -o _family_posterior.so
