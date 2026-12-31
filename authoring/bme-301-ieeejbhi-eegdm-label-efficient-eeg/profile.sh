#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name sql-301-profile-$$ --memory=3g --memory-swap=3g --network=none -e OMP_WAIT_POLICY=PASSIVE -i bmebench-a-$(basename "$PWD"):dev python3 -u - <<'PY'
import torch,time,numpy as np
from encoder import Encoder
x=np.random.default_rng(10).normal(size=(16,8,1000))*42
enc=Encoder()
z=enc(x)
for p in (1,2):
 torch.set_num_threads(p)
 for b in (8,4,2):
  t=time.monotonic()
  c=time.process_time()
  for _ in range(4): z1=np.concatenate([enc(v) for v in np.split(x,16//b)])
  print(p,b,(time.monotonic()-t)/4,(time.process_time()-c)/4,abs(z-z1).max())
PY
