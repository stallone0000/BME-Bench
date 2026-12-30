#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
for name in "$@"; do
 mkdir -p "$name-log"
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/../../../../tasks/$id/tests:/panel:ro" -v "$PWD:/private:ro" -v "$PWD/$name-log:/logs/verifier" "bmebench-b-$id:verify" bash -ec '
 cp -r /panel /tests
 case "$1" in
 round1) sh /private/round1/solve.sh ;;
 bypass) cp /private/bypass.cpp identify.cpp ;;
 static|strong|beam) cp /private/physics/core/*.h core/
 if [ "$1" != static ]; then cp "/private/$1.cpp" identify.cpp; fi ;;
 nop) ;;
 esac
 time /tests/test.sh
 cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak
 python3 -c "import json;print(json.load(open(\"/logs/verifier/results.json\"))[\"counts\"])"
 ' -- "$name" > "$name.log" 2>&1
 cat "$name.log"
done
