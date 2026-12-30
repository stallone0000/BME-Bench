#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
cd "$a/../../tasks/$id"
tar cf - tests | docker run --rm -i --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 4g "bmebench-a-$id:r1" bash -ec '
tar xf - -C /
sed -i "s/return x, self.response.d/return x + np.nan, self.response.d/" leapCT.py
bash /tests/test.sh
cat /logs/verifier/reward.txt
grep -m1 error /logs/verifier/results.json
test "$(cat /logs/verifier/reward.txt)" = 0.0
echo "# integrity test" >>sampler.py
bash /tests/test.sh
cat /logs/verifier/reward.txt
grep -m1 error /logs/verifier/results.json
test "$(cat /logs/verifier/reward.txt)" = 0.0'
