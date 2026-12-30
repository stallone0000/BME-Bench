#!/bin/bash
set -eu
cd "$(dirname "$0")"
i=$(basename "$(dirname "$PWD")")
t=$(realpath ../../../tasks/"$i")
python3 make.py "$t"
for c in strong-competent-baseline static standalone-bypass; do
mkdir -p "$c/log"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$PWD/$c:/workspace:ro" -v "$PWD/$c/log:/logs/verifier" bmebench-b-$i:verify /tests/test.sh
tail -c 400 "$c/log/results.json"
done
