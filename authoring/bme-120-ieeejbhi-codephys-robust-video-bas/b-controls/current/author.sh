set -eu
id=bme-120-ieeejbhi-codephys-robust-video-bas
b=$(realpath "$(dirname "$0")")
mkdir -p "$b/author_control"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/authoring/$id/a-controls/strong_competent_baseline:/original:ro" -v "$b/author_control:/logs/verifier" bmebench-b-$id:verify bash -ec "bash /original/solve.sh; /tests/test.sh"
