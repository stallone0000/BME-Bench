#!/bin/bash
set -eu
id=bme-221-neurips-thd-bar-topology-hierarchi
cd "$(dirname "$0")"
a=$PWD
t=$(realpath ../../tasks/$id)
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g --name "sql-221-$1-$2" -v "$a/a-controls:/controls:ro" -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:dev bash -ec '
case $1 in
oracle) /solution/solve.sh ;;
nop) sh /controls/nop.sh ;;
standalone_bypass) cp /controls/$1.py ./predict.py; python3 -c "import smoke, predict; assert len(predict.predict(smoke.sample()))==3" ;;
*) sed -i "/^    # Editable streaming encoder/q" model/norm_ms_quantizer.py
cat /controls/$1.inc >> model/norm_ms_quantizer.py ;;
esac
mkdir -p /logs/verifier
if [ "$2" = 218502 ]; then
    time bash /tests/test.sh
else
    cp -r /tests /tmp/check
    sed -i "s/^seed = .*/seed = $2/" /tmp/check/verify.py
    time bash /tmp/check/test.sh
fi
echo reward $(cat /logs/verifier/reward.txt)
cat /sys/fs/cgroup/memory.peak
' _ "$1" "$2"
