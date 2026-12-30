#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-104-ieeetmi-landmark-free-preoperative
for name; do
docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/../../../../tasks/$id/tests:/suite:ro" -v "$PWD/$name:/control:ro" bmebench-b-$id:verify bash -ec '
cp -r /suite /tests
bash /control/run.sh
bash /tests/test.sh >&2
cat /logs/verifier/results.json' > "$name.json" 2>"$name.log"
done
