#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker run --rm --name sql-270-assets-$$ --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network=none -v "$t/tests/data:/data:ro" -v "$a/extract.py:/extract.py:ro" -v "$(readlink -f "$a/upstream-repo"):/src:ro" -w /src "bmebench-a-$id:dev" bash -ec '
mkdir /out
python3 /extract.py
python3 - <<PY
from pathlib import Path
import numpy as np
files=sorted(Path("/out").glob("*.npy"))
assert len(files)==26
for f in files:
    p,q=np.load(f),np.load(Path("/data")/f.name)
    np.testing.assert_allclose(p,q,rtol=1e-12,atol=1e-12)
print("Verified all 26 numeric inputs")
PY'
