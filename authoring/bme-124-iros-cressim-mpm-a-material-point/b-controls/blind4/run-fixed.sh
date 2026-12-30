#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/..:/ctrl:ro" -v "$PWD/../../round3/previous-baseline:/prev:ro" -v "$PWD/../../../../tasks/$id/tests:/tests:ro" bmebench-b-$id:verify bash -ec '
case "$1" in
nop) ;;
bypass) cp /ctrl/blind3/bypass.cpp driver.cpp; g++ -static driver.cpp -o bench; ./bench >&2 ;;
archived) bash /prev/solve.sh ;;
static|cauchy|joint)
 cp /ctrl/blind3/ref/core/{constitutive_models,mpm_rigid_contact}.h core/
 if [[ $1 == cauchy ]]; then cp /ctrl/blind3/cauchy.cpp identify.cpp; fi
 if [[ $1 == joint ]]; then cp /ctrl/blind4/joint.cpp identify.cpp; fi ;;
esac
bash /tests/test.sh
cat /logs/verifier/reward.txt /sys/fs/cgroup/memory.peak >&2
cat /logs/verifier/results.json' -- "$1" > "$1-fixed.json" 2> "$1-fixed.log"
