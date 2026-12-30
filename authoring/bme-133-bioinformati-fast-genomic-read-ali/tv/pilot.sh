#!/bin/bash
set -eu
d=$(dirname "$(realpath "$0")")
a=$(dirname "$d")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
k=$1
r=$d/runs/$2
mkdir -p "$r"
opts=(-v "$d/trial/concentrated.py:/tests/concentrated.py:ro")
if [[ -n ${3:-} ]]; then
 sed "s/^seed = .*/seed = $3/" "$t/tests/panels.py" > "$r/panels.py"
 opts+=(-v "$r/panels.py:/tests/panels.py:ro")
fi
docker run --rm --network none --memory=3g --memory-swap=3g --cpus=2 -v "$t/tests:/tests:ro" "${opts[@]}" -v "$t/solution:/solution:ro" -v "$a/a-controls/frozen:/controls:ro" -v "$r:/logs/verifier" bmebench-a-$id:dev bash -ec '
case "$1" in
nop) ;;
oracle) bash /solution/solve.sh;;
*) bash /controls/install.sh "$1";;
esac
time bash /tests/test.sh
cat /sys/fs/cgroup/memory.peak
' _ "$k" > "$r/log" 2>&1
python3 -c 'import sys,json; x=json.load(open(sys.argv[1]));print(sys.argv[1],x["counts"],[round(y.get("value",-1),6) for y in x["cases"][-12:]],flush=True)' "$r/results.json"
