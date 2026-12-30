set -eu
id=bme-137-miccai-hemopic-a-physics-informed
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/tasks/$id/solution:/solution:ro" -v "$PWD/authoring/$id/b-controls/witness.py:/workspace/witness.py:ro" -e PYTHONPATH=/tests bmebench-b-$id:verify bash -c 'bash /solution/solve.sh && python3 witness.py'
