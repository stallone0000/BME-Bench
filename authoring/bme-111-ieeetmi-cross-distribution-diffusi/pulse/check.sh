set -eu
id=$(basename "$PWD")
t="$PWD/../../tasks/$id"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/pulse/physics.py:/physics.py:ro" -v "$PWD/b-controls/recheck/diagnose.py:/diagnose.py:ro" -e PYTHONPATH=/tests:/workspace bmebench-a-$id:dev bash -ec 'uname -m; id -u; python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; python3 /physics.py; python3 /diagnose.py'
