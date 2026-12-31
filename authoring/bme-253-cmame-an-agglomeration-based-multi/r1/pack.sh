#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
t=../../../tasks/$id
{ sed '/^import numpy/,$d' r0.sh; cat fit.py; echo PYTHON; } > "$t/solution/solve.sh"
sed 's/^    repeat=4/    repeat=1/' "$t/solution/solve.sh" > ../a-controls/strong_competent_baseline/solve.sh
sed -n '1,3p;/^cat >estimate.py/,$p' "$t/solution/solve.sh" > ../a-controls/standalone_bypass/solve.sh
sed '/^        if R>1:/,/^        delta=/{ /^        delta=/!d; }' "$t/solution/solve.sh" > ../a-controls/shared_geometry/solve.sh
