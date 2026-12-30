#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false,"error":"integrity, crash or timeout"}]}' >results.json
work=$(mktemp -d)
cleanup(){ rm -rf "$work"; }
trap cleanup EXIT
chmod 700 /tests
cd /workspace
sha256sum --quiet -c /tests/fixed.sha256 || exit 0
for file in leapCT.py detector.py geometry.py worker.py models.py path.py sampler.py prior.npy; do
    [[ -f $file && ! -L $file ]] || exit 0
    install -m 644 "$file" "$work/"
done
chmod 755 "$work"
cd "$work"
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' timeout -k 3 585 python3 -IB /tests/grade.py || exit 0
