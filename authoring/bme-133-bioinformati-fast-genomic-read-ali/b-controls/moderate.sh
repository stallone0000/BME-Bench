#!/bin/bash
set -eu
id=bme-133-bioinformati-fast-genomic-read-ali
b=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
mkdir -p "$b/moderate"
docker run --rm --network none --memory=3g --cpus=2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b/moderate:/logs/verifier" bmebench-b-$id:verify bash -ec '
bash /solution/solve.sh
sed -i "s/\.019\*size/.015*size/" pe.cpp
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
' > "$b/moderate/log" 2>&1
