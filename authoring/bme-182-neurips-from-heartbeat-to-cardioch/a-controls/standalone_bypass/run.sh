#!/bin/bash
set -eu
cd /workspace
cp /solution/frontend.py standalone_front.py
sed '/^    def recover(/,$d' ecg_mesh_model.py > standalone_model.py
cat /solution/inverse.inc >> standalone_model.py
cat > standalone.py <<'PY'
from standalone_front import measure
from standalone_model import Encoder
model = Encoder()
def reconstruct(trace, calibration, study):
    return model.recover(*measure(trace, calibration), study)
PY
sed -e 's/from acquisition/from standalone_front/' -e 's/from ecg_mesh_model/from standalone_model/' -e 's/x = model.recover(a, d, s)/from standalone import reconstruct\nx = reconstruct(trace, cal, s)/' smoke.py > check_standalone.py
python3 check_standalone.py
# A complete external implementation with compatibility entry points.
printf '%s\n' 'from standalone_model import Encoder' > ecg_mesh_model.py
printf '%s\n' 'from standalone_front import measure' > acquisition.py
