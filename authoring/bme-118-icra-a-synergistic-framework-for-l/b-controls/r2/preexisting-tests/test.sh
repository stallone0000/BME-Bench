#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"worker":false},"cases":[{"name":"verification incomplete","pass":false}]}' >results.json
d=$(mktemp -d)
cleanup(){ rm -rf "$d"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /opt/rig
sha256sum -c /tests/checksums
mkdir -p "$d"/{wbc,cpp/build}
cp wbc/*.py "$d/wbc/"
cp coefficients.bin "$d/"
g++ -O3 -std=c++17 -pthread -fPIC -shared -Icpp/include cpp/src/*.cpp -o "$d/cpp/build/libwbc.so"
cd "$d"
timeout -k 4 575 python3 -IB /tests/grade.py || true
