#!/bin/bash
set -eu
d=$(dirname "$(realpath "$0")")
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/solution:/opt/impl:ro" -v "$PWD/tests:/src:ro" -v "$d:/work:ro" -e PYTHONPATH=/workspace:/opt/impl:/src bmebench-a-$(basename "$PWD"):r1 python3 /work/diag.py 3672955783856779 82094513 2536675042316737
