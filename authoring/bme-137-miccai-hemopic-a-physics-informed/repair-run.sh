#!/bin/bash
set -eu
cd "$(dirname "$0")"
until grep -q '^peak ' calibration-dev.log && grep -q '^peak ' calibration-stress.log; do sleep 2; done
python3 -B recalibrate.py
bash final-checks.sh
