#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
t=$a/../../tasks/${a##*/}
docker run --rm --network none --memory 3g --cpus 2 -v "$t/tests:/tests:ro" -v "$a/audit.py:/workspace/audit.py:ro" "bmebench-a-${a##*/}:dev" python3 audit.py
