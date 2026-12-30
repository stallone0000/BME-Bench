#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
tag=bmebench-a-$id:dev
docker build -t "$tag" "$t/environment" >build.log 2>&1
docker run --rm --network none --cpus 2 --memory 3g -v "$t/solution:/solution:ro" "$tag" bash -ec 'bash /solution/solve.sh; python3 smoke.py' >smoke.log
for suite in frozen fresh pilot; do
 (for i in 5 6; do bash run.sh "$suite" oracle "$i" > "$suite-oracle-$i.log" 2>&1; done) &
done
for ctrl in nop standalone_bypass decoupled_or_static strong_competent_baseline previous_oracle b_strong independent_strong; do
 bash run.sh frozen "$ctrl" 5 > "frozen-$ctrl-5.log" 2>&1 &
done
wait
