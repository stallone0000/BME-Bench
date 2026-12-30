#!/bin/bash
set -eu
bash /solution/solve.sh
# Supply the previous preview's spatial confidence throughout this preview.
# Still integrate the two risk equations for the returned confidence.
sed -i "s/(0.6 \* h + 0.4 \* l).clamp(0, 1))/probe.carry)/" sampling.py
grep -q 'op.x(t, y), probe.carry' sampling.py
