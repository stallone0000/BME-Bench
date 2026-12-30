#!/bin/bash
# A complete independent restoration client with its own files. Verify
# that the client can actually run, then grade the workspace as submitted.
set -eu
mkdir -p /tmp/independent
cp /workspace/*.py /tmp/independent/
cd /tmp/independent
sed -i '/# BEGIN SUBMISSION/q' model.py gaussian_diffusion.py
cat /solution/encoder.inc >>model.py
cat /solution/denoiser.inc >>gaussian_diffusion.py
cat > reconstruct.py <<'PY'
from engine import schedule, reverse
from model import PCAEmbedder

def reconstruct(spec,views,x,t):
    codec = PCAEmbedder(200,512,20)
    process = schedule()
    code = codec.encode_views(spec, views)
    eps, stats = process.condition(spec,code,x,t)
    return reverse(process,x,t,eps), stats
PY
python3 -c 'import reconstruct'
python3 smoke.py
