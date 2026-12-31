#!/bin/bash
a=$(dirname "$0")
"$a/docker.sh" bash -c "cp $1 /workspace/utils/simulation.py; python3 -IB -c 'import sys; sys.path.insert(0,\"/tests\"); import grade; grade.main(${2:-31824},${3:-12})'; cat /sys/fs/cgroup/memory.peak"
