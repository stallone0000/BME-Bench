#!/bin/bash
set -eu
cd /workspace
cp /controls/robust.py /controls/horizon.py .
cat > plan.py <<'PY'
from robust import track
from horizon import optimize

def plan(reference, clouds, anchor):
    centres=track(reference,clouds,anchor)
    return centres,optimize(reference,centres)
PY
