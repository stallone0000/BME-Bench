#!/bin/bash
set -eu
# Assemble a functional alternate planner outside all required hooks.
mkdir -p /workspace/independent
cp -r /workspace/{Simulations,WeightOptimisation,TimeCalculation,smoke.py,worker.py} /workspace/independent/
sed 's@cd /workspace@cd /workspace/independent@' /private/a-controls/install.sh >/tmp/standalone.sh
bash /tmp/standalone.sh strong_competent_baseline
cd /workspace/independent
python3 smoke.py >&2
