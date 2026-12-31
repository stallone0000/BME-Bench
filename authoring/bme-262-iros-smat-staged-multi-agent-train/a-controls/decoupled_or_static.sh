#!/bin/sh
set -eu
sed -i '/^# Compensation extension$/q' /workspace/exo_policy.py
cat /controls/decoupled_or_static.py >> /workspace/exo_policy.py
