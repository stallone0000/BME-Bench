#!/bin/bash
set -eu
# Share the exact production loss implementation. Replace just the estimator.
bash /solution/solve.sh
cp /controls/huber.py utils/calibration.py
