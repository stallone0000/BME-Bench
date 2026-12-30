#!/bin/bash
set -eu
cp "$(dirname "$0")/dense.py" /workspace/dense.py
python3 -c 'import dense'
