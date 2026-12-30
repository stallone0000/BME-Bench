#!/bin/bash
set -eu
cd /workspace
cp /solution/{profile_graph.cpp,cell.py,diffusion.py} .
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -shared -fPIC profile_graph.cpp -o _profile.so
python3 smoke.py
