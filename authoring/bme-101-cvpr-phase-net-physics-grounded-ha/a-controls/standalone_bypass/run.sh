#!/bin/bash
set -eu
cp /control/estimate.py /workspace/
python3 -B -c 'from estimate import estimate'
