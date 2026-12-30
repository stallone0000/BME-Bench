#!/bin/bash
set -eu
cd /workspace
sed '/^if __name__/,$d' /solution/standalone.py > panel.py
echo 'run = predict' >> panel.py
python3 smoke.py
