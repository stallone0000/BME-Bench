set -eu
d=$(dirname "$(realpath "$0")")
id=bme-132-medicalphysi-compressed-radiothera
t=$PWD/tasks/$id
docker run --rm --network none --cpus 2 --memory 3g -v "$t/tests:/tests:ro" -v "$d:/private:ro" -v "$t/solution:/solution:ro" -v "$d/oracle.json":/native.json:ro bmebench-b-$id:verify bash -ec 'bash /solution/solve.sh; python3 -IB /private/check.py'
