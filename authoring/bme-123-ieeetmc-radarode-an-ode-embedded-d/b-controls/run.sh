#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
cd "$(dirname "$0")"
for mode in "$@"; do
mkdir -p "$mode"
docker run --rm --cpus 2 --memory 4096m --network none -v "$PWD/../../../tasks/$id/tests:/tests:ro" -v "$PWD:/controls:ro" -v "$PWD/$mode:/logs/verifier" bmebench-b-$id:verify bash -c 'python3 /controls/install.py "$1" && /tests/test.sh' _ "$mode" >"$mode/out" 2>&1
done
