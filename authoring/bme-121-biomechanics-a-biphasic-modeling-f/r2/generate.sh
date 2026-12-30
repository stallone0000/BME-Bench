set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" bmebench-a-$id:dev sh /tests/generate.sh >r2/dev.json
python3 - <<'PY'
import json
assert json.load(open('r2/dev.json'))[:8]==json.load(open('r2/b-original/fixtures.json'))
PY
cp r2/dev.json "$t/tests/fixtures.json"
