#!/bin/bash
set -eu
cd /workspace
python3 /controls/standalone_bypass/standalone.py
cp /controls/standalone_bypass/standalone.py dataset/replay.py
