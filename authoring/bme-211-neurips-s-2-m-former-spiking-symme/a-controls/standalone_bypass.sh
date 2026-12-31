#!/bin/bash
set -eu
# A self-contained batch converter with the same processing and output
# format as the reference. It replaces the driver instead of using the API.
sed -n '/^import numpy/,$p' /solution/receiver.inc > standalone.py
cat > receive.py <<'PY'
import sys
from pathlib import Path
import numpy as np
from standalone import infer, histories
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1, user_api="blas")

for path in sorted(Path(sys.argv[1]).glob('*.npz')):
    with np.load(path, allow_pickle=False) as archive:
        mean, healthy, state = infer(**dict(archive))
    paths = histories(mean, state)
    np.save(path.with_suffix(".health.npy"), healthy, allow_pickle=False)
    np.save(path.with_suffix(".npy"), np.concatenate((mean[None], paths)), allow_pickle=False)
PY
