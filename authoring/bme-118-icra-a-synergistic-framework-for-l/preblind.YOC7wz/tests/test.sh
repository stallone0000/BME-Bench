#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"setup":false},"cases":[{"name":"setup","pass":false}]}' > results.json
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
chmod 700 /tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset WBC_LIB PYTHONPATH PYTHONHOME
cd /opt/rig
sha256sum -c /tests/rig.sha256
mkdir -p "$tmp"/{plant,client}/cpp/build
cp -r wbc coefficients.bin "$tmp/plant/"
g++ -O3 -std=c++17 -pthread -fPIC -shared -Icpp/include cpp/src/*.cpp -o "$tmp/plant/cpp/build/libwbc.so"
cp -r "$tmp/plant/." "$tmp/client/"
cp /tests/client.py "$tmp/client/"
chmod 711 "$tmp"
chmod -R a+rX "$tmp/client"
cd "$tmp"
timeout -k 4 570 python3 -IB /tests/check.py || echo 'verification failed'
