set -eu
id=bme-111-ieeetmi-cross-distribution-diffusi
b="$PWD/authoring/$id/b-controls/recheck"
for x in check diagnose; do
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$b/repeat:/oracle:ro" -v "$b/$x.py:/$x.py:ro" -e PYTHONPATH=/oracle:/tests:/workspace bmebench-b-$id:verify python3 "/$x.py" > "$b/$x.log"
done
