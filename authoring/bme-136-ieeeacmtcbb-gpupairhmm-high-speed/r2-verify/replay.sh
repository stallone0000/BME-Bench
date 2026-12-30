#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker build -t "bmebench-a-$id:r2" "$t/environment"
trap 'docker rmi -f "bmebench-a-$id:r2" || true' EXIT
python3 -B "$a/r1-identity.py" > "$a/r2-verify/identity.log"
python3 -B "$a/r2-audit.py" > "$a/r2-verify/input-audit.log"
"$a/r2-check.sh" dev2 fresh1 dev3 fresh2 fresh3 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop r1_with_resume
"$a/r2-bound.sh" > "$a/r2-verify/bound.log"
"$a/r2-repeat.sh"
python3 -B "$a/r2-report.py"
