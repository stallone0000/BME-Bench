#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
dir=$(cd "$(dirname "$0")" && pwd)
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$dir:/controls:ro" bmebench-b-$id:verify bash -ec '
cp -r /hidden /tests
case "$1" in
  adaptive) python3 /controls/implement.py adaptive;;
  archived) mkdir /solution; cp /controls/old-solver/* /solution; sh /solution/solve.sh;;
  nop) true;;
  *) PYTHONPATH=. python3 /controls/make.py "$1";;
esac
/tests/test.sh
case "$1" in archived) expected=1.0;; *) expected=0.0;; esac
test "$(cat /logs/verifier/reward.txt)" = "$expected"
cat /logs/verifier/results.json
' bash "$1" > "$dir/$1.json"
