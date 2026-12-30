set -eu
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a/motion/witness.py:/workspace/witness.py:ro" -e PYTHONPATH=/tests bmebench-a-$id:dev bash -c 'bash /solution/solve.sh && python3 -u witness.py'
