#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-126-npjdigitalme-rapid-prediction-of-c
t=$(realpath "../../../../tasks/$id")
mkdir -p reverse
docker run --rm --network none --cpus 2 --memory 4g --memory-swap 4g -v "$PWD/reverse:/logs/verifier" -v "$t/solution:/solution:ro" -v "$t/tests:/frozen:ro" bmebench-b-$id:verify bash -ec '
cp -r /frozen /tests
sed -i "s/for i in range(40):/for i in reversed(range(40)):/" /tests/worker.py
bash /solution/solve.sh
/tests/test.sh
cat /logs/verifier/reward.txt' > reverse/log 2>&1
python3 - <<'PY'
from summary import load
a=load("oracle")
b=load("reverse")
assert a[1:]==b[1:]
print("All per-heart checks and aggregate values match in reverse order.")
PY
