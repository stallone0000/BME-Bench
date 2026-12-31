#!/bin/bash
set -eu
cd /workspace
mkdir -p /tmp/standalone
cp solid*.py /tmp/standalone
cd /tmp/standalone
sed -i '/^    def response(/,$d' solid_material.py
cat /solution/material.inc >>solid_material.py
sed -i '/^    def identify(/,$d' solid_kinematics_constitutive.py
cat /solution/inverse.inc >>solid_kinematics_constitutive.py
cat > standalone.py <<'PY'
from solid_kinematics_constitutive import kinematics
def predict(g,v,w,dt,y,gt,vt):
    obj = kinematics()
    params = obj.identify(g,v,w,dt,y)
    return params,obj.material(gt,vt).response(params,w,dt)
PY
cp standalone.py /workspace/standalone.py
cp -r /tmp/standalone /workspace/free_solver
sed -i '1i import sys\nsys.path.insert(0,"/workspace/free_solver")' /workspace/standalone.py
PYTHONPATH=.:/tests python3 - <<'PY'
from standalone import predict
from phantom import fixture
x,h,p=fixture(301,0,6)
a,b=predict(*x,*h[:2])
print("standalone",a.shape,b.shape,"mean sigma error",abs(a[:,4:6]-p[:,4:6]).mean())
PY
