#!/bin/bash
set -eu
cp /controls/decoupled_or_static.py register_to_atlas.py
python3 -B smoke.py
