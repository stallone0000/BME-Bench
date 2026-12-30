#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-127-npjdigitalme-bridging-data-gaps-of
for mode in "$@"; do
mkdir -p "$mode"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -e CONTROL="$mode" -v "$PWD:/ctrl:ro" -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD/$mode:/logs/verifier" bmebench-b-$id:verify bash -ec '
case "$CONTROL" in
winner-run|archive) cp /ctrl/winner/models/replay.py models/; cp /ctrl/winner/dataset/replay.py dataset/ ;;
nop) ;;
*) cp /ctrl/strong.py dataset/replay.py; cp /ctrl/encoder.py models/replay.py
if [ "$CONTROL" = bypass ]; then cp /ctrl/bypass.py models/replay.py; fi ;;
esac
/tests/test.sh
cat /logs/verifier/reward.txt'
done
