set -eu
cd "$(dirname "$0")"
a=$(cd ../.. && pwd)
id=$(basename "$a")
docker run --rm --network none --memory=2800m -e OPENBLAS_NUM_THREADS=1 -v "$PWD:/study" -v "$a/round2/unseen:/out" -v "$a/b-controls/independent/ref/bench:/workspace/solver:ro" bmebench-a-$id:dev "$@"
