#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run --rm --network none --cpus 2 --memory 3g \
  -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$PWD/tasks/$id/solution:/solution:ro" \
  -v "$PWD/authoring/$id/b-controls/deadline.py:/deadline.py:ro" \
  bmebench-b-$id:verify bash -ec '
cp -r /hidden /tests
sh /solution/solve.sh
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
/usr/bin/python3 -IB /deadline.py "$(mktemp -d)"
'
