#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
sed -i '/^    def identify(/,$d' solid_kinematics_constitutive.py
sed '/^        for c in (3\./,$d' /controls/strong.inc >>solid_kinematics_constitutive.py
cat >>solid_kinematics_constitutive.py <<'PY'
        for c in (1.,.8,.6,.6,.6,.6,.6,.6,.6,.6):
            p = self.iterate(p,self.levels,c)
        return p
PY
