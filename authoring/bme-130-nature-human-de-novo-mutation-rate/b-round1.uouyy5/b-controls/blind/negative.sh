#!/bin/bash
set -eu
id=bme-130-nature-human-de-novo-mutation-rate
for fault in operator memory; do
 docker run --rm --network none --memory 3g -v "$PWD/tasks/$id/tests:/frozen:ro" bmebench-b-$id:verify bash -ec '
 cp -r /frozen /tests
 if [[ "$1" = operator ]]; then
 echo "def eval_assignment(*args): return None" >> consistency.py
 else
 echo "allocation = np.ones(72000000); import time; time.sleep(2)" >> consistency.py
 fi
 /tests/test.sh
 test "$(cat /logs/verifier/reward.txt)" = 0.0
 ' _ "$fault"
done
