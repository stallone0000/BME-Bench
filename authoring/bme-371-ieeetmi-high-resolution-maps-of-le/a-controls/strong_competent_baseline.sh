#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py register_to_atlas.py
python3 -B smoke.py
