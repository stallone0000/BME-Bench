#!/bin/bash
set -eu
mkdir -p external
cp /controls/strong_competent_baseline/*.py external/
cp audit.py replay.py smoke.py external/
cd external
python3 smoke.py
