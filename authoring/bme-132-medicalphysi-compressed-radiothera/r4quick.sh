set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=$PWD/../../tasks/$id
src=$PWD/r4/$1
shift
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$src:/solution:ro" -v "$t/tests/courses.py:/workspace/courses.py:ro" -v "$PWD/r4/quick.py:/workspace/quick.py:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 quick.py "$@"' _ "$@"
