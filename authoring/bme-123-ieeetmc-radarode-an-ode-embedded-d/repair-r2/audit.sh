#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
a=$(dirname "$here")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
python3 "$a/audit.py" >public.sha256
(cd "$t"; sha256sum -c "$here/public.sha256"; diff -ru environment/nets tests/ref_nets; bash -n tests/test.sh; bash -n solution/solve.sh; find . -type f -print0 | sort -z | xargs -0 sha256sum > "$here/freeze.sha256")
(cd "$a/a-controls/r1_winner"; sha256sum -c files.sha256; diff -ru nets "$a/b-controls/roleb_v2/r1_winner")
for split in stress independent blind holdout0 holdout1 holdout2; do
    diff -ru -I '^BASE_SEED = ' "$t/tests" "$split-tests"
done
docker run --rm --cpus 2 --memory 4096m --network none -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" -v "$here/crosscheck.py:/check.py:ro" -v "$a/equivalence.py:/original.py:ro" -v "$(readlink -f "$a/upstream-repo")/Projects/radarODE_plus:/up:ro" "bmebench-a-$id:dev" bash -ec '
export PYTHONPATH=/workspace:/tests
python3 /original.py
bash /solution/solve.sh
python3 smoke.py
python3 /original.py
python3 /check.py'
