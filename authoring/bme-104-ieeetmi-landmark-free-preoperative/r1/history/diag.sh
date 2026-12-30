#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
a=authoring/$id
t=tasks/$id
docker run --rm -e SEED="${1:-582916}" --network none --cpus 2 --memory 4g -v "$PWD/$t:/input:ro" -v "$PWD/$a/r1:/work:ro" bmebench-a-$id:r1 bash -ec 'cp /input/environment/engine.py .; cp -r /input/tests /tests; bash /input/solution/solve.sh; python3 /work/diag.py'
