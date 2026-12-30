set -eu
id=bme-129-recomb-hierarchical-spatio-tempora
d=$PWD/authoring/$id/blind-NvEHnM
t=$PWD/tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$d/replay:/logs/verifier" bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; /tests/test.sh; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak'
