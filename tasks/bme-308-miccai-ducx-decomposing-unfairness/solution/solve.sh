#!/bin/bash
set -eu
cd "$(dirname "$0")"
cat estimate.py audit.py > /workspace/fairness_posthoc.py
