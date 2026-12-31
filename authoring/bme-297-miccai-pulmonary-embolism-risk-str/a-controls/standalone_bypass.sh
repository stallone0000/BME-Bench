#!/bin/bash
# Provide a complete external pipeline without installing into either module.
cat > standalone.py <<'PY'
from pipeline import prepare, align
import numpy as np
PY
cat /controls/{reg,field}.inc >> standalone.py
cat >>standalone.py <<'PY'
def solve(raw):
    case = prepare(raw)
    d = register(case)
    return d, recover(align(case, d), d)
PY
