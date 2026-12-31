#!/bin/bash
# Retain buffer inference for tags and the entire spatial and temporal model.
# Fit one static capture profile per lot.
set -eu
bash /solution/solve.sh
sed -i '/^    buffer, group = chemistry/a\    group = group // 2' inverse.py
