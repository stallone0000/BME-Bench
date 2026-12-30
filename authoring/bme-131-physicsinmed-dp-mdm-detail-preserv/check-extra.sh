#!/bin/bash
set -eu
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T="$(dirname "$(dirname "$A")")/tasks/$id"
IMG="bmebench-a-$id:dev"
docker run --rm -i --network none --memory 2800m --cpus 2 -v "$T/tests:/tests:ro" -v "$A/a-controls/standalone_bypass:/solo:ro" "$IMG" python3 - <<'PY'
from physics import *
import sys
sys.path.extend(['/solo','/tests'])
import scans,reconstruct
rng=np.random.default_rng(5728)
a=(rng.normal(size=(31,24,6))+1j*rng.normal(size=(31,24,6))).astype('F')
for b in [ifft2c(fft2c(a)),row2im(im2row(a,(3,4)),a.shape,(3,4))]:
    print('relative round trip error',np.linalg.norm(b-a)/np.linalg.norm(a))
    np.testing.assert_allclose(b,a,atol=2e-6)
scores=[]
for i,(family,spec) in enumerate((f,s) for f,group in scans.REGIMES.items() for s in group):
    scan,truth=scans.create(i,family,spec)
    x,p=reconstruct.reconstruct(**scan)
    assert np.isfinite(x).all() and np.isfinite(p).all()
    scores.append(scans.score(scan,truth,x,p))
print('Independent CLI core on the same acquisitions, outside scored route',np.mean(scores,0))
PY
