set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
id=${PWD##*/}
task=$(realpath "../../tasks/$id")
tag="bmebench-a-$id:r2"
box="bme161-a2-$$"
cleanup() { docker rm -f "$box" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
container_run() {
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --name "$box" --network none --memory=4g --memory-swap=4g "$@"
}
