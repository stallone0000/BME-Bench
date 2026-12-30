#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
docker run --rm --memory=3g --cpus=2 --network none -v "$t/tests:/tests:ro" \
  -v "$PWD/audit.py:/audit.py:ro" -e PYTHONPATH=/workspace:/tests \
  "bmebench-a-$id:dev" python3 -B /audit.py
