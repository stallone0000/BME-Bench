#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
name=$1
suite=$2
mode=$3
s=$t/solution
if [ "$name" != oracle ]; then s="$a/a-controls/$name"; fi
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -r "$t/tests" "$dir/tests"
mkdir -p "$dir/logs/verifier" "$a/repair"
case "$suite" in
    dev) seed=739103 ;;
    pilot) seed=16005111 ;;
    blind) seed=9502373 ;;
    holdout) seed=48192733 ;;
    stress) seed=31796281 ;;
    replica) seed=69583921 ;;
    fresh) seed=22015439
           cat "$a/repair/stress.py" >> "$dir/tests/generator.py" ;;
    *) exit 2 ;;
esac
sed -i "s/seed = 739103 +/seed = $seed +/" "$dir/tests/generator.py"
grep -q "seed = $seed +" "$dir/tests/generator.py"
out="$a/repair/$name-$suite-$mode"
docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$dir/tests:/tests:ro" -v "$dir/logs:/logs" -v "$s:/solution:ro" "bmebench-a-$id:dev" \
  bash -ec '/solution/solve.sh; /tests/test.sh; cat /logs/verifier/reward.txt; cat /sys/fs/cgroup/memory.peak' 2>&1 | tee "$out.log"
cp "$dir/logs/verifier/results.json" "$out.json"
python3 - "$out.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print(r['counts'],r['elapsed_sec'],r['peak_rss_mib'])
for name,row in [*r["regime_metrics"].items(),("pool",r["pooled_metrics"])]:
    print(name[:4],*(f"{x['rate']:.5f}" for x in row.values()))
PY
