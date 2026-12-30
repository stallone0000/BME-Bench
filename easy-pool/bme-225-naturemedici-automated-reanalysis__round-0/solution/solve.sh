#!/bin/bash
set -euo pipefail

src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd /workspace
g++ -O3 -std=c++17 -fPIC -shared "$src/phase.cpp" -o phase.so
sed -i '/^# Extension point/,$ { /^# Extension point/!d; }' utils.py run_small_filtering.py
cat "$src/history.py" >>run_small_filtering.py
cat "$src/emission.py" "$src/kernel.py" >>utils.py
