#!/bin/bash
set -eu
# Full reconstruction logic installed as an independent module, no in-tree edits.
cp /solution/predict_save.py /workspace/standalone.py
sed 's/from predict_save import recover/from standalone import recover/' smoke.py > /tmp/solo.py
PYTHONPATH=/workspace python3 /tmp/solo.py
