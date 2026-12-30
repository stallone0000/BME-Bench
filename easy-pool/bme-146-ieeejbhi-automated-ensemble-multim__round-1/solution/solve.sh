#!/bin/bash
set -eu
cd /workspace
sed -i '/^def explain(/,$d' src/interpretability_vision.py
cat /solution/explain.py >> src/interpretability_vision.py
cat /solution/calibration.py /solution/design.py /solution/session.py > src/ensemble.py
