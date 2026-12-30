#!/bin/bash
set -eu
id=bme-132-medicalphysi-compressed-radiothera
b=$(dirname "$(realpath "$0")")
t=$(realpath "$b/../../../../tasks/$id")
mkdir -p "$b/$1/log"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/input:ro" -v "$b/$1:/control:ro" -v "$b/$1/log:/out" bmebench-b-$id:verify bash -ec 'cp -r /input /tests; if test -e /control/engine; then cp -r /control/engine .; elif test -e /control/solve.sh; then bash /control/solve.sh; fi; python3 -m compileall -q engine; /tests/test.sh; cp /logs/verifier/* /out/; cat /logs/verifier/reward.txt' | tee "$b/$1/run.log"
