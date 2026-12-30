#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/..:/controls:ro" -v "$PWD/../../../../tasks/$id/tests:/checks:ro" "bmebench-b-$id:verify" bash -ec '
cp -r /checks /tests
case "$1" in
nop) ;;
bypass) cp /controls/bypass.cpp driver.cpp; g++ -static driver.cpp -o bench; ./bench >&2 ;;
static|strong) cp /controls/independent/ref/core/{constitutive_models,mpm_rigid_contact}.h core/; if [[ $1 == strong ]]; then cp /controls/strong.cpp identify.cpp; fi ;;
symmetric) cp /controls/independent/ref/core/{constitutive_models,mpm_rigid_contact}.h core/; cp /controls/independent/symmetric.cpp identify.cpp ;;
archived) cp /controls/ref/core/* core/; cp /controls/strong.cpp identify.cpp ;;
*) exit 1;;
esac
/tests/test.sh >&2
cat /logs/verifier/reward.txt >&2
cat /sys/fs/cgroup/memory.peak >&2
cat /logs/verifier/results.json' -- "$1" > "$1.json" 2> "$1.log"
