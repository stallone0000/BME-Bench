#!/bin/bash
set -eu
cd "$(dirname "$0")"
docker run --rm --network none -v "$PWD:/out" -v "$PWD/../../../tasks/bme-124-iros-cressim-mpm-a-material-point/tests:/checks:ro" bmebench-b-bme-124-iros-cressim-mpm-a-material-point:verify sh -ec 'cp /out/ref/core/* core/; cp /checks/observer.cpp .; ./build.sh; cp bench /out/refbench'
