#!/bin/bash
# usage: replay.sh control... ; runs the frozen hidden suite on controls/<name>/{fit.py,NewtonSolver.cpp}
cd "$(dirname "$0")"
id=bme-121-biomechanics-a-biphasic-modeling-f
for name in "$@"; do
d=$PWD/controls/$name
docker run --rm --network none --cpus 2 --memory 4096m -v "$d":/control:ro \
  -v "/data/shared/benchmarks/bme-bench/tasks/$id/tests":/suite:ro "bmebench-b-$id:verify" bash -c '
cp -r /suite /tests
cp /control/fit.py .
cp /control/NewtonSolver.cpp src/NewtonSolver/
s=$(date +%s.%N); bash /tests/test.sh >&2; e=$(date +%s.%N)
python3 -c "print(\"verify_sec\", $e - $s)" >&2
echo "reward $(cat /logs/verifier/reward.txt)" >&2
cat /logs/verifier/results.json' > "$d/results.json" 2> "$d/run.log"
echo "$name $(tail -2 $d/run.log | tr '\n' ' ')"
done
