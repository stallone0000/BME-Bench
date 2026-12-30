#!/bin/bash
set -eu
/controls/strong_competent_baseline/solve.sh
python3 smoke.py
