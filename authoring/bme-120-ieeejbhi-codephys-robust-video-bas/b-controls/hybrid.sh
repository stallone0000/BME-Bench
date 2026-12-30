#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-120-ieeejbhi-codephys-robust-video-bas
t=$(realpath ../../../tasks/$id)
mkdir -p hybrid
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/tests:/source:ro" -v "$t/solution:/solution:ro" -v "$PWD/strong.py:/workspace/strong.py:ro" -v "$PWD/hybrid:/logs/verifier" bmebench-b-$id:verify bash -ec '
cp -r /source /tests
bash /solution/solve.sh
sed -i "s/return measure(rgb, reference, response, lag)/import strong\n        args = rgb, reference, response, lag\n        return measure(*args)[0], strong.measure(*args)[1]/" spatial.py
/tests/test.sh
chmod 755 /logs/verifier
tail -16 /logs/verifier/results.json
'
