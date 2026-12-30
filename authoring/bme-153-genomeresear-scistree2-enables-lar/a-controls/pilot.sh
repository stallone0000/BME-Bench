#!/bin/bash
set -eu
id=bme-153-genomeresear-scistree2-enables-lar
c=authoring/$id/a-controls
docker run --rm --cpus=2 --memory=4g --network=none -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/tests -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$c:/controls:ro" bmebench-a-$id:r1 python3 /controls/stream_pilot.py "$@"
