#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/independent
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
mkdir -p fresh/logs
cp -rT strong/code fresh/code
sed -i '/^def refine(/r line.py' fresh/code/decoder.py
sed -i '/for i in np.argsort/c\    for i in np.argsort(-rows[:,4]+(np.arange(len(rows))<len(old))*0.15):' fresh/code/evaluation_hook.py
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/fresh/code:/workspace:ro" -v "$PWD/fresh/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
tail -7 fresh/logs/verifier/results.json
