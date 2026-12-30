#!/bin/bash
set -eu
cd "$(dirname "$0")"
i=$(basename "$(dirname "$PWD")")
t=$(realpath ../../../tasks/"$i")
mkdir -p demod/log
cp strong-competent-baseline/*.py demod/
sed -i 's/ph\[ok\]=np.unwrap(p\[ok\])/carrier=np.arange(n)*2*np.pi*1.1\/100\n            ph[ok]=np.unwrap(p[ok]-carrier[ok])+carrier[ok]/' demod/graph.py
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$PWD/demod:/workspace:ro" -v "$PWD/demod/log:/logs/verifier" bmebench-b-$i:verify /tests/test.sh
tail -c 400 demod/log/results.json
