#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/raise NotImplementedError/,$d' unilateral.py
cat "$here/infer.inc" >> unilateral.py
sed -i '/raise NotImplementedError/,$d' bilateral.py
cat "$here/assess.inc" >> bilateral.py
cat >>bilateral.py <<'PY'

    @staticmethod
    def plan(case, posterior, miss):
        from planning import optimize
        return optimize(case, miss)
PY
cp "$here/planning.py" .
