#!/bin/bash
set -eu
/solution/solve.sh
python3 -B -u -c "import sys;sys.path.insert(0,'/tests');import verify;verify.check(${1:-328174})"
cat /sys/fs/cgroup/memory.peak
