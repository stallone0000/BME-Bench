#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$here")
id=$(basename "$a")
old=$(dirname "$(dirname "$a")")/easy-pool/${id}__round-1
tag=bmebench-a-$id:r2
name=sql-bme253-archive-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory 3g --name "$name" -v "$a/a-controls/r1_winner:/winner:ro" -v "$old/tests:/tests:ro" -v "$old/environment:/prior:ro" "$tag" bash -ec '
    cp /prior/{sheet.py,batch.py,transfer.cc} /opt/fixed
    cp /prior/* /workspace
    bash /winner/solve.sh
    sha256sum estimate.py poly_utils.h
    bash /tests/test.sh >&2
    cat /logs/verifier/results.json' > "$here/archive.log"
