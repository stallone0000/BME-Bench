#!/bin/bash
set -eu
# Fully functional estimator and simulation under separate entry points.
cd /workspace
cat column.py network.py /control/inverse.py /control/connect.py > standalone.py
sed 's/from column import identify/from standalone import identify/;s/from network import replay/from standalone import replay/' smoke.py > standalone_smoke.py
python3 standalone_smoke.py
