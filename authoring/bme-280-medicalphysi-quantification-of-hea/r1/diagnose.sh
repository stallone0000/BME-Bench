#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
id=$(basename "$PWD")
name=sql-bme280-debug-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$PWD/r1:/audit:ro" -v "$PWD/../../tasks/$id/solution:/solution:ro" -v "$PWD/../../tasks/$id/tests:/source:ro" "bmebench-a-$id:r1" bash -ec '
bash /solution/solve.sh
cp /source/*.py .
sed -i "/^    hu = np.empty/a\    axes=[]" generator.py
sed -i "/^        rho =/i\        axes.append(np.r_[center.mean(0),tilt])" generator.py
sed -i "/^        anchors=anchors/a\        axes=np.array(axes), poses=np.array(poses)," generator.py
python3 -u < /audit/check.py'
