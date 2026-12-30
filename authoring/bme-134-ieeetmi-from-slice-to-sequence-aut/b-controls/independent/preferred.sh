#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/independent
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
mkdir -p preferred/logs
cp -rT strong/code preferred/code
sed -i '/^def refine(/r line.py' preferred/code/decoder.py
sed -i '/for i in np.argsort/c\    for i in np.argsort(-rows[:,4]+(np.arange(len(rows))<len(old))*0.15):' preferred/code/evaluation_hook.py
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/preferred/code:/workspace:ro" -v "$PWD/preferred/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
tail -7 preferred/logs/verifier/results.json
