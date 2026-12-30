#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
t=$PWD/tasks/$id
b=$(dirname "$(realpath "$0")")
for variant in strong static bypass; do
 mkdir -p "$b/$variant"
 docker run --rm --gpus all --network none --memory 3g -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b:/controls:ro" -v "$b/$variant:/logs/verifier" bmebench-b-$id:verify bash -ec '
 case "$1" in
 strong) python3 /solution/install.py /controls/competent.inc;;
 static) python3 /solution/install.py -;;
 bypass) cp /controls/bypass.cpp main.cu; nvcc -std=c++17 -arch=sm_121 main.cu -o engine; ./engine < smoke.in > smoke.bin;;
 esac
 /tests/test.sh
 cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak
 ' bash "$variant"
done
