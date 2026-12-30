#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
for control in "$@"; do
 mkdir -p "$control/log"
 docker run --network none --rm --cpus=2 --memory=3g -v "$PWD/../../../../tasks/$id/tests:/tests:ro" -v "$PWD:/controls:ro" -v "$PWD/$control/log:/logs/verifier" "bmebench-b-$id:verify" bash -ec '
 case "$1" in
 static|strong|adapted) cp /controls/model/core/*.h core/ ;;
 winner) cd /controls/winner; sha256sum -c hashes; cp core/*.h /workspace/core/; cd /workspace ;;
 esac
 if test -f "/controls/$1/identify.cpp"; then cp "/controls/$1/identify.cpp" .; fi
 bash /tests/test.sh
 cat /logs/verifier/reward.txt
 cat /sys/fs/cgroup/memory.peak
 ' -- "$control" > "$control.log" 2>&1
done
