#!/bin/bash
set -eu
id=bme-132-medicalphysi-compressed-radiothera
c=$(dirname "$(realpath "$0")")
t=$(realpath "$c/../../../../tasks/$id")
mkdir -p "$c/$1/log"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/input:ro" -v "$c/$1:/control:ro" -v "$c/$1/log:/out" bmebench-b-$id:verify bash -c 'cp -r /input /tests; if test -e /control/engine; then cp -r /control/engine .; fi; /tests/test.sh; cp /logs/verifier/* /out/; cat /logs/verifier/reward.txt'
