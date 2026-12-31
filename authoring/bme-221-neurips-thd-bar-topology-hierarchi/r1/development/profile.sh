#!/bin/bash
set -eu
name=sql-221-profile-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:r1 bash -ec '/solution/solve.sh; PYTHONPATH=/tests python3 -u -c "
import evaluate as e,time,numpy as np,cProfile,pstats
from threadpoolctl import threadpool_limits
from model.norm_ms_quantizer import NormMSVectorQuantizer
frames,_=e.generate_recording(np.random.default_rng(10),e.build_regime_specs()[0])
for n in [2,1]:
 with threadpool_limits(limits=n,user_api=\"blas\"):
    m=NormMSVectorQuantizer()
    prof=cProfile.Profile()
    t=time.monotonic()
    prof.enable()
    for f in frames: m(f)
    prof.disable()
    print(n,time.monotonic()-t)
    pstats.Stats(prof).sort_stats(\"tottime\").print_stats(12)
"'
