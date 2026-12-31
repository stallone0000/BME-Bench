#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
tag=bmebench-a-$id:dev
name=sql-bme280-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "$name" -v "$PWD/a-controls:/controls:ro" -v "$PWD/../../tasks/$id/solution:/solution:ro" -v "$PWD/../../tasks/$id/tests:/source:ro" "$tag" bash -ec '
case "$1" in
 oracle) bash /solution/solve.sh; python3 smoke.py;;
 standalone_bypass) cp /controls/standalone_bypass.py ./standalone.py; sed "s/from helpers import recover/from standalone import recover/" smoke.py | python3;;
 nop) ;;
 *) cat /controls/"$1".py >>helpers.py;;
esac
mkdir -p /tests
cp /source/* /tests/
sed -i "s/main(child, 31071, 12)/main(child, $2, 12)/" /tests/verify.py
start=$(date +%s)
bash /tests/test.sh || echo "worker failed"
echo "elapsed=$(($(date +%s)-start)) peak=$(cat /sys/fs/cgroup/memory.peak) reward=$(cat /logs/verifier/reward.txt)"
' bash "$@"
