#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
g++ -O3 -std=c++17 "$src/search.cpp" -o expand
g++ -O3 -std=c++17 -shared -fPIC "$src/transport.cpp" -o transport.so
sed -i '/^def temporal(/,$d' vertex_labeling_util.py
sed -i '/^def infer(/,$d' v_optimizer.py
cat "$src/metrics.py" >> vertex_labeling_util.py
cat "$src/engine.py" "$src/compress.py" >> v_optimizer.py
