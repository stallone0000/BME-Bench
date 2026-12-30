set -eu
id=${PWD##*/}
t=$(realpath ../../tasks/$id)
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$PWD/r2:/aux:ro" -v "$t/solution:/solution:ro" bmebench-a-$id:dev bash -ec '
./build.sh
python3 smoke.py >/dev/stderr
/solution/solve.sh
./build.sh
python3 smoke.py >/dev/stderr
PYTHONPATH=/tests:. python3 /aux/audit.py' >r2/audit.json
