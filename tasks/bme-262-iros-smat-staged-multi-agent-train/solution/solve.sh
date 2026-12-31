#!/bin/sh
set -eu
cd /workspace
sed -i '/^# Compensation extension$/q' exo_policy.py
cat "$(dirname "$0")/adaptation.py" >> exo_policy.py
