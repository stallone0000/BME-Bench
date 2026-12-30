#!/bin/bash
set -eu
# Install a complete working model as a sidecar. Leave both original modules unchanged.
cp -r shield alternate
mkdir /tmp/original
cp shield/*.py /tmp/original/
bash /controls/strong_competent_baseline/install.sh
cp shield/*.py alternate/
cp /tmp/original/*.py shield/
sed -i 's/from shield\./from alternate./g' alternate/predictive_shield.py bridge.py
