#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-118-icra-a-synergistic-framework-for-l
for mode in nop standalone-bypass static strong; do
 mkdir -p "$mode"
 docker run --rm --network none --cpus 2 -m 3g -v "$PWD:/controls:ro" -v "$PWD/$mode:/logs/verifier" -v "$PWD/../../../tasks/$id/tests:/frozen:ro" b118-public bash -ec "python3 /controls/install.py $mode; cp -r /frozen /tests; /tests/test.sh" > "$mode/log" 2>&1
 tail -3 "$mode/log"
done
