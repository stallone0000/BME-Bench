#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
tag=bmebench-a-$id:dev
cd "$a"
for log in fresh2 dev2 decoupled_or_static; do
  until grep -q '^peak ' "$log.log"; do sleep 2; done
done
mv {dev1,dev2,fresh1,fresh2,nop,standalone_bypass,strong_competent_baseline,decoupled_or_static,image}.log calibration/
cd "$t"
python3 "$a/limits.py" '0.320 0.285 0.0133 0.238 0.1225 0.0280' '0.350 0.313 0.0179 0.272 0.151 0.0340'
cp tests/* "$a/blind/"
sed -i 's/^SEED = .*/SEED = 71044693/' "$a/blind/grade.py"
docker build -q -t "$tag" environment | tee "$a/image.log"
cd "$a"
series(){
    for i in 1 2; do
        "$a/run" oracle "$2" >"$1$i.log" 2>&1
        tail -6 "$1$i.log"
    done
}
series fresh "$a/blind" &
blindpid=$!
series dev "$t/tests" &
devpid=$!
for c in nop standalone_bypass strong_competent_baseline decoupled_or_static; do
  "$a/run" "$c" > "$a/$c.log" 2>&1
  tail -5 "$a/$c.log"
done
wait "$blindpid"
wait "$devpid"
