#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-158-miccai-digs-dynamic-cbct-reconstru
t="$(realpath "../../../tasks/$id")"
while docker ps --filter name=bme158-r2- --format '{{.Names}}'|grep -q 'final$'; do sleep 2; done
for sub in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop oracle; do
  test -e "$sub/final/end.txt"
  mv "$sub/final" "$sub/prior"
done
mv oracle/heldout oracle/second_subjects
mv oracle/smoke third_lock/old_smoke
mv fresh third_lock/fresh
mv fresh.offset third_lock/fresh.offset
mv "$t/tests" third_lock/original
mv staged_tests "$t/tests"
bash final_lock.sh
