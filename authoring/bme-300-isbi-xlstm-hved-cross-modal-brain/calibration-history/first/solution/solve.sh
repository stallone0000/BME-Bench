#!/bin/bash
set -eu
cd /workspace
sed -i '/    # Extension/,$d' fusion.py
cat >>fusion.py <<'PY'
    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        from calibration import correct
        return correct(scan, atlas, present, noise)
PY
sed -i '/    # Extension/,$d' branches.py
cat >>branches.py <<'PY'
    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        from tissue import estimate
        return estimate(delta, sd, present, signature, psf, local, context)
PY
cp /solution/{tissue,calibration}.py /workspace/
cc -O3 -shared -fPIC /solution/sweep.c -lm -o /workspace/sweep.so
