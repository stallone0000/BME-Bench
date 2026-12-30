#!/bin/bash
set -eu
cp /solution/predict.py /workspace/predict.py
cd /workspace
python3 -c 'from predict import estimate'
