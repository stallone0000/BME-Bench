#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
t=$(realpath "../../tasks/$(basename "$PWD")")
export PYTHONDONTWRITEBYTECODE=1
python3 trace.py >evidence/trace.log
cmp LICENSE upstream-repo/LICENSE
test "$(git -C upstream-repo -c safe.directory="$(realpath upstream-repo)" rev-parse HEAD)" = "$(python3 -c 'import json; print(json.load(open("seed_spec.json"))["head_sha"])')"
python3 audit.py
(cd "$t"; sed -n '/^```text$/,/^```$/p' "$OLDPWD/PUBLIC-HANDOFF.md" | sed '1d;$d' | sha256sum -c -; test -x solution/solve.sh && test -x tests/test.sh)
python3 report.py
python3 status.py
