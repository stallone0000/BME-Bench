#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
t=$(realpath "../../tasks/$(basename "$a")")
tag=bmebench-a-$(basename "$a"):r1
label=$1
seed=$2
dest=$a/r1/$label-$seed
mkdir -p "$dest"
name="sql-221-r1-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "$name" -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/frozen:ro" -v "$dest:/logs/verifier" "$tag" bash -ec '
cp -r /frozen /tests
if [ "$2" != dev ]; then
    sed -i "s/^SUITE_SEED = .*/SUITE_SEED = $2/" /tests/evaluate.py
fi
case $1 in
oracle*) /solution/solve.sh; python3 smoke.py ;;
nop) bash /controls/nop/nop.sh ;;
standalone_bypass) cp /controls/$1/predict.py .; python3 -c "import smoke, predict; assert len(predict.predict(smoke.sample()))==3"; sed -i "/^    # Editable streaming encoder/q" model/norm_ms_quantizer.py; cat /controls/$1/encoder.inc >> model/norm_ms_quantizer.py ;;
r0_winner) cp /controls/$1/norm_ms_quantizer.py model/ ;;
*) sed -i "/^    # Editable streaming encoder/q" model/norm_ms_quantizer.py
cat /controls/$1/encoder.inc >> model/norm_ms_quantizer.py ;;
esac
sha256sum model/norm_ms_quantizer.py /tests/evaluate.py /workspace/CONTRACT.md
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
cat /sys/fs/cgroup/memory.peak
' _ "$label" "$seed" 2>&1 | tee "$dest"/run.log
