#!/bin/bash
set -euo pipefail
src="$(dirname "$(realpath "$0")")"
cd /workspace
cp "$src"/engine.py .
g++ -O3 -std=c++17 -fPIC -shared "$src"/{search,align}.cpp -o kernels.so
sed -i 's/raise NotImplementedError/from engine import evidence\n        return evidence(sample)/' features.py
sed -i 's/raise NotImplementedError/from engine import reduce_panel\n        return reduce_panel(gapped, confidence, depths, k, getattr(self, "paths", None))/' labels.py
