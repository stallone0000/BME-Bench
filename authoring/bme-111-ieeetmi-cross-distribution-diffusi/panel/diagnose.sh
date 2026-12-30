set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$PWD/$1:/candidate:ro" -v "$a/b-controls/independent/diagnose.py:/diag:ro" bmebench-a-$id:dev bash -ec 'bash /candidate/solve.sh; sed "s/(5,4)/(5,)/" /diag > /tmp/d.py; python3 -u /tmp/d.py'
