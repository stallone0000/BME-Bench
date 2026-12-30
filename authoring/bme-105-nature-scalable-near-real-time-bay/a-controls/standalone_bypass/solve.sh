#!/bin/bash
set -eu
cd /workspace
cp /solution/standalone.py .
python3 standalone.py < tiny.in
