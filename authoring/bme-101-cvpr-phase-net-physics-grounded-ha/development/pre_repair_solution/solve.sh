#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cp spatial.py temporal.py /workspace/
cd /workspace
python3 -B smoke.py
