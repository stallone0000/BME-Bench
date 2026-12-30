#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
id=$(basename "$PWD")
for s in 7112901 503184251 64077513; do
    if [[ -n ${1:-} && "$s" != "$1" ]]; then continue; fi
    docker run --rm --memory 3g --memory-swap 3g --cpus 2 --network none -v "$PWD/repair/verified-$s-1/tests:/tests:ro" -v "$PWD/b-controls/r1/audit.py:/audit.py:ro" bmebench-a-$id:dev python3 -IB /audit.py /tmp >"repair/physics-$s.txt"
done
