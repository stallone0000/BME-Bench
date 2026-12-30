#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >results.json
tmp=$(mktemp -d)
mode=$(stat -c %a /tests)
cleanup(){
    rm -rf "$tmp"
    chmod "$mode" /tests
}
trap cleanup EXIT
chmod 700 /tests
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /tests
(cd /opt/decoder && sha256sum -c /tests/manifest) || exit 0
python3 -IB /tests/judge.py "$tmp" || exit 0
