#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test -f regression/results.json && test -f fresh_b/results.json && test -f dev_b_fixed/results.json
python3 validate_pair.py fresh_a fresh_b
python3 validate_pair.py dev_a dev_b_fixed
python3 margins.py regression fresh_a dev_a
diff -qr validation initial/validation
mv validation initial/frozen_copy
mv fresh validation
mv fresh_a val_a
mv fresh_b val_b
mv dev_b_fixed dev_b
cp fresh_probe.log probe.log
./manifest.sh > preflight.log
diff -u freeze.sha256 manifest.sha256
cd ..
/data/shared/envs/harbor-bench/bin/python r2/audit.py | tee r2/audit.log
