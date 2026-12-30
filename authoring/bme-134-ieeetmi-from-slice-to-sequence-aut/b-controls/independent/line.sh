#!/bin/bash
set -eu
id=bme-134-ieeetmi-from-slice-to-sequence-aut
t=$PWD/tasks/$id
cd authoring/$id/b-controls/independent
image=bmebench-b-$id:verify
docker build -t "$image" "$t/environment"
trap 'docker rmi -f "$image" || true' EXIT
mkdir -p line/logs
cp -rT strong/code line/code
sed -i '/^def refine(/r line.py' line/code/decoder.py
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/line/code:/workspace:ro" -v "$PWD/line/logs:/logs" -v "$t/tests:/tests:ro" "$image" /tests/test.sh
tail -7 line/logs/verifier/results.json
