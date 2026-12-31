#!/bin/sh
set -eu
sed -i '/^# Compensation extension$/q' /workspace/exo_policy.py
cat /controls/strong_competent_baseline.py >> /workspace/exo_policy.py
