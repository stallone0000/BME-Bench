#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
t=$PWD/tasks/$id
b=$PWD/authoring/$id/b-controls
tag=bmebench-b-$id:verify
trap 'docker rmi -f "$tag" || true' EXIT
docker build -q -t "$tag" "$t/environment"
for mode in "$@"; do
 mkdir -p "$b/$mode"
 docker run --rm --network none --gpus all --memory 3g --memory-swap 3g --cpus 2 \
  -v "$t/tests:/tests:ro" -v "$b:/control:ro" -v "$t/solution:/oracle:ro" -v "$b/$mode:/logs/verifier" \
  "$tag" bash -ec '
    case "$1" in
      standalone-bypass) cp /control/bypass.cu main.cu; make engine; ./engine;;
      diagnosis) python3 /oracle/install.py /control/diagnosis.inc;;
      static) python3 /oracle/install.py -;;
      strong) python3 /oracle/install.py /control/strong.inc;;
      oracle) python3 /oracle/install.py;;
    esac
    /tests/test.sh
    cat /logs/verifier/reward.txt
    cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak
  ' bash "$mode"
done
