#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
r=$PWD
a=$(dirname "$r")
t=$(dirname "$(dirname "$a")")/tasks/${a##*/}
(cd "$t"; sha256sum solution/* tests/* environment/CONTRACT.md) >freeze.sha256
test ! -e fresh
python3 - <<'PY' >seed
import secrets
print(secrets.randbits(31))
PY
cp -r "$t/tests" fresh
sed -i "s/20261231/$(cat seed)/" fresh/phantom_sim.py
cat seed
