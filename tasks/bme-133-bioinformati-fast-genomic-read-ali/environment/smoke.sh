#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
make -j2
./mapper < tiny.in | python3 -c '
import sys
out = sys.stdin.read().splitlines()
assert 0 <= int(out[0]) <= 64 and len(out) == int(out[0]) + 1
for line in out[1:]:
    locus, x, y = line.split()
    assert int(locus) in (0,1) and set(x+y) <= set("MID")
print("Interface OK. No alignment or score checks performed.")
'
