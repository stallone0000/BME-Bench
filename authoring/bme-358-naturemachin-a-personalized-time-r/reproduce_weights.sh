#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
mkdir -p reproduced
cp "$t/environment/model.py" train.py reproduced/
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --memory-swap=3g --network none -v "$PWD/reproduced:/workspace" -e PYTHONDONTWRITEBYTECODE=1 "bmebench-base-physics-robotics:arm64" python3 train.py
python3 - <<'PY'
import zipfile,os
with zipfile.ZipFile('reproduced/atlas.npz') as z,zipfile.ZipFile('reproduced/frozen.npz','w') as out:
    for k in z.namelist():
        m=zipfile.ZipInfo(k)
        m.create_system=0
        m.external_attr=32
        out.writestr(m,z.read(k))
PY
cmp reproduced/frozen.npz "$t/environment/atlas.npz"
