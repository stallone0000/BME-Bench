#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
tag=bmebench-a-$id:r1
name=sql-bme280-r1-$$
out="$PWD/r1/$3"
mkdir -p "$out"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$PWD/a-controls:/controls:ro" -v "$PWD/../../tasks/$id/solution:/solution:ro" -v "$PWD/../../tasks/$id/tests:/source:ro" -v "$out:/logs/verifier" "$tag" bash -ec '
case "$1" in
 oracle) bash /solution/solve.sh; python3 smoke.py;;
 standalone_bypass) cp /controls/standalone_bypass.py standalone.py; echo "from standalone import recover" >> helpers.py; python3 smoke.py;;
 nop) ;;
 r0_winner) cat /controls/r0_winner/suffix.py >> helpers.py; cmp helpers.py /controls/r0_winner/helpers.py;;
 *) cat /controls/"$1".py >>helpers.py;;
esac
mkdir -p /tests
cp /source/*.py /source/test.sh /tests/
if [[ "$2" != dev ]]; then sed -i "s/^BASE_SEED = .*/BASE_SEED = $2/" /tests/generator.py; fi
sha256sum helpers.py /tests/* > /logs/verifier/hashes
bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /sys/fs/cgroup/memory.peak
chmod a+r /logs/verifier/*
' bash "$@" | tee "$out/stdout"
