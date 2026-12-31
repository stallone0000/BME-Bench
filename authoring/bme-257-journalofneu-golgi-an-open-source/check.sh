#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
"$a/docker.sh" -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$a:/private:ro" -v "$(realpath "$a/upstream-repo"):/pinned:ro" "bmebench-a-$id:r1" bash -ec '
python3 smoke.py
/solution/solve.sh
python3 smoke.py --run
python3 /private/crosscheck.py
python3 /private/r1/mechanisms.py
' | tee "$a/r1/crosscheck.log"
