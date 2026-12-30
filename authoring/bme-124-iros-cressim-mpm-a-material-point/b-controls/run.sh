#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
mkdir -p "$1-log"
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD:/controls:ro" -v "$PWD/../../../tasks/$id/tests:/checks:ro" -v "$PWD/$1-log:/logs/verifier" "bmebench-b-$id:verify" bash -ec '
cp -r /checks /tests
case "$1" in
nop) ;;
bypass) cp /controls/bypass.cpp driver.cpp; g++ -static driver.cpp -o bench ;;
static|strong) cp /controls/ref/core/* core/; if [[ $1 == strong ]]; then cp /controls/strong.cpp identify.cpp; fi ;;
esac
/tests/test.sh' -- "$1"
cat "$1-log/reward.txt"; head -7 "$1-log/results.json"
