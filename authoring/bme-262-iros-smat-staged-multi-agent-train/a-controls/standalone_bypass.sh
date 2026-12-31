#!/bin/sh
set -eu
sed -i '/^# Compensation extension$/q' /workspace/exo_policy.py
cat /controls/standalone_bypass.py >> /workspace/exo_policy.py
