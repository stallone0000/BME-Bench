#!/bin/bash
set -eu
# Complete working projection in a separate package with its own entry point.
mkdir -p standalone
cp /solution/*.py standalone/
cp /workspace/smoke.py standalone/
python3 standalone/smoke.py
