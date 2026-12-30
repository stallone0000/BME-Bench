#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-158-miccai-digs-dynamic-cbct-reconstru
t="$(realpath "../../../tasks/$id")"
while docker ps --filter name=bme158-r2- --format '{{.Names}}'|grep -q 'final$'; do sleep 2; done
for sub in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop oracle; do
  test -e "$sub/final/end.txt"
  mv "$sub/final" "$sub/pre_release"
done
mv oracle/heldout oracle/first_subjects
mv oracle/smoke second_lock/old_smoke
mv fresh second_lock/fresh
mv fresh.offset second_lock/fresh.offset
mv "$t/tests" second_lock/original
mv staged_tests "$t/tests"
sed -i 's/0.01945/0.0198/' limits.json
bash final_lock.sh
