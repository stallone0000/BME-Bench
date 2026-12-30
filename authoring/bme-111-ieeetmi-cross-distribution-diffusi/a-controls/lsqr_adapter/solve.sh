#!/bin/bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
cd /workspace
cp "$src/detector.py" .
sed '/from smoke import/d;/^if __name__/,$d' "$src/standalone.py" >leapCT.py
cat >>leapCT.py <<'PY'
from detector import Response

class CTReconstructor:
    def __init__(self,data):
        self.response = Response(data)
        self.estimate = reconstruct(data)

    def apply_data_consistency(self,x,stage):
        return self.estimate,self.response.d,self.response.b,0,.8

    def A(self,f):
        return self.response.project(f)

    def AT(self,g):
        return self.response.backproject(g)
PY
