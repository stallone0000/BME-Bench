#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
sed -i '/^    # PANEL EXTENSION/,$!b; /^    # PANEL EXTENSION/!d' att_mil.py
cat "$src/extension" >> att_mil.py
g++ -shared -fPIC -O3 -march=native -ffast-math -std=c++17 "$src/panel.cpp" -o panel.so
