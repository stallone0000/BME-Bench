#!/bin/sh
set -eu
# Deliver a separate, numerically complete program. Leave both source units untouched.
mkdir -p /workspace/alternative
cp -r evaluation preprocessing pipeline.py /workspace/alternative/
cd /workspace/alternative
sh /controls/strong_competent_baseline.sh
