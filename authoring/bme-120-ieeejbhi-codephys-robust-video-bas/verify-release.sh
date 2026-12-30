#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
docker build --network none -t "bmebench-a-$id:dev" "$t/environment" > optical/release/build.log 2>&1
run_pair() {
 for i in 1 2; do suite=$2 bash replay-release.sh oracle_"$1$i" >/dev/null; done
}
run_pair dev "$t/tests" & dev=$!
run_pair fresh "$a/optical/fresh" & fresh=$!
run_pair unseen "$a/optical/unseen" & unseen=$!
for name in strong_competent_baseline blind_strong decoupled_or_static nop standalone_bypass; do
 bash replay-release.sh "$name" >/dev/null
done
wait "$dev"
wait "$fresh"
wait "$unseen"
