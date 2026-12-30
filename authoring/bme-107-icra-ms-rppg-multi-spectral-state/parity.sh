#!/bin/bash
set -eu -o pipefail
a=$(cd "$(dirname "$0")"; pwd)
docker run --network none --rm --cpus 2 --memory 3g -v "$a/upstream-repo:/upstream:ro" -v "$a/parity.py:/parity.py:ro" "bmebench-a-${a##*/}:dev" python3 /parity.py | tee "$a/parity.log"
