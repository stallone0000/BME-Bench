#!/bin/bash
set -eu
id=bme-133-bioinformati-fast-genomic-read-ali
b=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
mkdir -p "$b/$1"
docker run --rm --network none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b:/controls:ro" -v "$b/$1:/logs/verifier" bmebench-b-$id:verify bash -ec '
case "$1" in
oracle*) bash /solution/solve.sh ;;
nop) ;;
*) bash /controls/install.sh "$1";;
esac
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
' _ "$1" > "$b/$1/log" 2>&1
