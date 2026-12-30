#!/bin/bash
set -eu
cp "$(dirname "$0")/standalone.py" /workspace/
cd /workspace
python3 standalone.py
