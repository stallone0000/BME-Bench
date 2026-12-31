#!/bin/bash
set -eu
a=$(realpath "$(dirname "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
dev=bmebench-a-$id:dev
seed=$(sed -n 's/^seed=//p' "$a/report.py")
mkdir -p "$a/pilots"
for key in final1 final2 hold1 hold2 strong_competent_baseline nop standalone_bypass decoupled_or_static; do
    for path in "$a/$key.log" "$a/$key.log.time"; do
        if [ -e "$path" ]; then mv "$path" "$a/pilots/"; fi
    done
done
python3 -B "$a/limits.py"
docker build -q -t "$dev" "$t/environment"
(
  for key in hold1 hold2; do bash "$a/run.sh" oracle "$key" "$seed"; done
) &
stress=$!
(
  for key in final1 final2; do bash "$a/run.sh" oracle "$key"; done
) &
devruns=$!
for key in strong_competent_baseline standalone_bypass nop decoupled_or_static; do
    bash "$a/run.sh" "$key" "$key"
done
wait "$stress"
wait "$devruns"
python3 -B "$a/summary.py" final1 final2 hold1 hold2 strong_competent_baseline decoupled_or_static
