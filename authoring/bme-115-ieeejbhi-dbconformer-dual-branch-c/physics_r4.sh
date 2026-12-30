set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath ../../tasks/$id)
extra=()
if [[ "$1" != dev ]]; then extra=(-v "$PWD/results/r4/$1/phantom.py:/tests/phantom.py:ro"); fi
docker run --rm --network none --cpus 2 --memory 3g -v "$task/tests:/tests:ro" "${extra[@]}" -v "$PWD/audit_r4.py:/audit.py:ro" bmebench-a-$id:dev python3 /audit.py
