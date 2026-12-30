#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
p=$PWD/authoring/$id/r2
docker run --rm --cpus 2 --memory 4g --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$p/audit.py:/audit.py:ro" "bmebench-a-$id:r2" python3 -Bu /audit.py "$@"
