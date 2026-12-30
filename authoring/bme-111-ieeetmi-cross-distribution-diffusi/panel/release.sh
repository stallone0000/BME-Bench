#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
img=bmebench-a-$id:dev
python3 stress.py
python3 audit.py
sha256sum fresh/* > fresh.sha256
docker build -t "$img" "$t/environment" > build.log 2>&1
docker image inspect "$img" --format '{{.Id}} {{.Architecture}}' > image.txt
(cd "$a"; bash panel/check.sh > panel/check.log) &
for suite in dev fresh;do
  tests=$t/tests
  if [[ "$suite" = fresh ]];then tests=$PWD/fresh;fi
  (for n in 1 2;do bash run.sh "$suite$n" "$t/solution" "$tests"; done) &
done
(for c in nop standalone_bypass decoupled_or_static; do bash run.sh "$c" "$a/a-controls/panel/$c"; done) &
bash run.sh strong_competent_baseline "$a/a-controls/panel/strong_competent_baseline" &
wait
