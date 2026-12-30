#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash benchmark.sh '
test "$(id -u)" = 0
test -f /usr/share/common-licenses/GPL-3
sha256sum CONTRACT.md
export PYTHONPATH=/workspace:/tests
python3 /private/check_contacts.py
/solution/solve.sh
mkdir /tmp/check
cp /tests/{exact.py,exact.cpp} /tmp/check
g++ -O3 -std=c++17 -shared -fPIC /tmp/check/exact.cpp -o /tmp/check/sum.so
export PYTHONPATH=/tmp/check:$PYTHONPATH
python3 /private/validate.py
python3 /private/check_outputs.py
' | tee logs/repair-audited
