#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a="$PWD"
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
docker build -q -t "bmebench-a-$id:dev" "$t/environment" > image.txt
docker run --rm --network none --memory 3g --cpus 2 -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec 'python3 smoke.py; bash /solution/solve.sh; python3 smoke.py' > smoke.log 2>&1
for c in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
 ./run "$c" > "$c.log" 2>&1
 tail -6 "$c.log"
done &
p=$!
for seed in dev 495201631; do
 for i in 1 2; do
    ./run oracle "$seed" > "$seed.$i.log" 2>&1
    tail -6 "$seed.$i.log"
 done
done
wait $p
