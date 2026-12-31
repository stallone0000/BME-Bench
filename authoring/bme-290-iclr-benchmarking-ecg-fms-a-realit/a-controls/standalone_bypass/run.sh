#!/bin/bash
set -eu
cp /control/repair.py /workspace/
python3 -c 'from repair import estimate'
