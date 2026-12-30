#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
cd "$a"
n=$(cat r2/final)
seed=$(cat "r2/validation$n.seed")
(cd "$t"; sha256sum -c "$a/r2/freeze$n.sha256")
sha256sum -c r2/control.sha256
docker build --network none -t bmebench-a-$id:r2 "$t/environment"
trap 'docker rmi -f "bmebench-a-$id:r2" || true' EXIT
bash validate2.sh "$n"
bash run2.sh oracle replay-dev
bash run2.sh oracle replay-fresh "$seed"
bash run2.sh strong_competent_baseline replay-strongfresh "$seed"
for src in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop r2_short r2_cold; do
    bash run2.sh "$src" "replay-$src"
done
cd r2
for pair in dev:dev fresh:fresh strongfresh:strongfresh winner:r1_winner strong:strong_competent_baseline static:decoupled_or_static bypass:standalone_bypass nop:nop short:r2_short cold:r2_cold; do
    cmp "${pair%:*}$n/results.json" "replay-${pair#*:}/results.json"
done
