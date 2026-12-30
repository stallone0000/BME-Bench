#!/bin/bash
set -eu
cd /workspace
g++ -O3 -ffp-contract=off -std=c++17 -fPIC -shared /solution/search.cpp -o search.so
sed -i '/^# Extension point/,$d' trajectory.py
cat /solution/extension.py >> trajectory.py
