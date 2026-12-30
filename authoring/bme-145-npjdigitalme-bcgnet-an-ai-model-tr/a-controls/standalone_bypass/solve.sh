#!/bin/bash
set -eu
cp /solution/recovery.py /workspace/standalone.py
cat >> /workspace/standalone.py <<'PY'

def predict(pad,witness,preload):
    f,h,s=force(pad,witness,preload)
    hr,b=transfer(f,h)
    return dict(heartbeat=hr,breath=b,breath_bandpass=f,heartbeat_bandpass=h,snore_bandpass=s)
PY
