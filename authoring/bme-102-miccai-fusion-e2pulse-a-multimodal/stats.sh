#!/bin/bash
cd "$(dirname "$0")"
docker run --rm --network none -v "$PWD:/runstats:ro" -w /runstats bmebench-a-${PWD##*/}:dev python3 stats.py "$@"
