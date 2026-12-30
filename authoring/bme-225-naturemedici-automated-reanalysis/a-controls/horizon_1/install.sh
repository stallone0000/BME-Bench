#!/bin/bash
set -eu
bash /solution/solve.sh
sed -i 's/(\*law), 3)/(*law), 1)/' /workspace/run_small_filtering.py
grep -qF '(*law), 1)' /workspace/run_small_filtering.py
