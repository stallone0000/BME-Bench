#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
sed -i '/^    def identify(/,$d' solid_kinematics_constitutive.py
cat /controls/strong.inc >>solid_kinematics_constitutive.py
