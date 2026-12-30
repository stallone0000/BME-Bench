#!/bin/bash
set -eu
id=bme-133-bioinformati-fast-genomic-read-ali
b=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
mkdir -p "$b/previous-$1"
docker run --rm -v "$t/solution:/solution:ro" --network none --memory=3g --cpus=2 -v "$PWD/authoring/$id/previous-B.HpIso1/tests:/tests:ro"  -v "$b:/controls:ro" -v "$b/previous-$1:/logs/verifier" bmebench-b-$id:verify bash -ec '
case "$1" in
nop) ;;
oracle) bash /solution/solve.sh;;
*) bash /controls/install.sh "$1";;
esac
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
' _ "$1" > "$b/previous-$1/log" 2>&1
