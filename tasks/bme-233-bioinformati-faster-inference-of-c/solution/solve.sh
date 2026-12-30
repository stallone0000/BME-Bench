#!/bin/bash
set -eu
cd "$(dirname "$0")"
cp migration.py lift.py /workspace/sfs/
cd /workspace
python3 -B smoke.py
