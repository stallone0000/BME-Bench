set -eu
t="$PWD/../../tasks/$(basename "$PWD")"
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" -v "$PWD/crosscheck.py:/brute.py:ro" -e PYTHONPATH=/workspace:/tests "bmebench-a-$(basename "$PWD"):dev" bash -ec '/solution/solve.sh; python3 smoke.py; python3 /brute.py'
