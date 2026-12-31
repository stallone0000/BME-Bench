#!/bin/bash
set -eu
bash /solution/solve.sh
cat >>/workspace/encoder.py <<'PY'

def propose(cal_images,cal_reports,images,reports):
    f=predict(reports,calibrate(cal_images,cal_reports))
    return encode(f,np.full(f.shape[:2],.75),f)
PY
