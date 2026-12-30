#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../tasks/$id")
for kind in "$@"; do
  mkdir -p "$kind/logs"
  cp "$t"/environment/*.py "$kind/"
  if [[ $kind = bypass ]]; then
    echo 'import numpy as np' > "$kind/predict.py"
    cat edges.inc >> "$kind/predict.py"
    printf 'class ModelInference:\n    def __init__(self,c):\n        self.case=c\n        self.coeff=edge_features(c["xyz"],c["edges"],c["moment"],c["fractions"])\n    def run(self):\n        f,d,p=self.estimate()\n        m=self.travel(d,np.r_[f,self.case["leads"]])\n        m[1:]=np.minimum(m[0],m[1:]+self.case["delay"][:,None])\n        return dict(focus=f,d=d,picks=p,maps=m,lead=self.select(m),coeff=self.coeff)\n' >> "$kind/predict.py"
    cat methods.inc static.inc >> "$kind/predict.py"
  elif [[ $kind != nop ]]; then
    sed -i '/# EDIT BELOW/q' "$kind"/{predict,integral_transform}.py
    cat edges.inc >> "$kind/integral_transform.py"
    cat methods.inc "$kind.inc" >> "$kind/predict.py"
  fi
  docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/$kind:/workspace:ro" -v "$PWD/$kind/logs:/logs/verifier" -v "$t/tests:/tests:ro" bmebench-b-$id:verify bash -c 'if [[ $1 != nop ]]; then python3 smoke.py || exit 1; fi; /tests/test.sh' _ "$kind"
done
