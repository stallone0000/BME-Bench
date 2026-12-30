#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
t=$PWD/tasks/$id
b=$(dirname "$(realpath "$0")")
docker build -t bmebench-b-$id:verify "$t/environment"
for variant in bypass conditional identifier archived static strong; do
 mkdir -p "$b/$variant"
 docker run --rm --gpus all --network none --memory 3g --cpus 2 -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$b:/controls:ro" -v "$b/$variant:/logs/verifier" bmebench-b-$id:verify bash -ec '
 case "$1" in
 conditional|identifier) python3 /solution/install.py; sed -i "/^\/\/ BEGIN EDIT/r /controls/$1.inc" tuningconfigs.hpp; grep -F -f /controls/$1.inc tuningconfigs.hpp;;
 archived) python3 /controls/install.py;;
 strong) python3 /solution/install.py /controls/strong.inc;;
 static) python3 /solution/install.py -;;
 bypass) cp /controls/bypass.cpp main.cu; nvcc -std=c++17 -arch=sm_121 main.cu -o engine; ./engine < smoke.in > smoke.bin;;
 esac
 /tests/test.sh
 cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak
 ' bash "$variant"
done
