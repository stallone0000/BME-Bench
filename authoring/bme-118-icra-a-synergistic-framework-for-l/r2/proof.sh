#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
n=$1
a=$(dirname "$PWD")
root=$(dirname "$(dirname "$a")")
t=$root/tasks/$(basename "$a")
python3 -B restore.py
python3 -B contract.py
(cd "$a" && sha256sum -c r2/control.sha256)
(cd "$t" && sha256sum -c "$a/r2/freeze$n.sha256")
(cd "$t" && sed -n '/^[0-9a-f]\{64\}  /p' "$a/PUBLIC-HANDOFF.md" | sha256sum -c -)
(cd "$t/environment" && sha256sum -c ../tests/checksums)
for src in cpp/src/{cosserat,solvers}.cpp; do
  cmp "$a/upstream-repo/$src" "$t/environment/$src"
done
cmp "$a/upstream-repo/trainedModel/wbc_models.bin" "$t/environment/coefficients.bin"
git -C "$a/upstream-repo" rev-parse HEAD
for script in "$a/"{run2,rerun2,validate2}.sh "$t/tests/test.sh" "$t/solution/solve.sh" ./{replay1,freeze,others}.sh; do
  bash -n "$script"
done
python3 -B report.py "$n"
