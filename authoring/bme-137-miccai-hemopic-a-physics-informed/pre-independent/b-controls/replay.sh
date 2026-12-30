set -eu
cd "$(dirname "$0")"
id=bme-137-miccai-hemopic-a-physics-informed
task=$(realpath ../../../tasks/$id)
for name in diagnostic remaining; do
 docker run --rm --network none --cpus 2 --memory 3g -v "$task/solution:/solution:ro" -v "$PWD/$name/tests:/tests:ro" -v "$PWD/$name/logs:/logs/verifier" bmebench-b-$id:verify bash -c 'bash /solution/solve.sh && /tests/test.sh' > "$name/run.log" 2>&1
done
