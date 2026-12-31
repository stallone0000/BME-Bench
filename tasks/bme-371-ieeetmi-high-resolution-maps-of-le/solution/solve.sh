#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/estimate.py" register_to_atlas.py
python3 -B smoke.py
