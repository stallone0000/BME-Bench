#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p results
for suite in dev fresh; do
  key=$(cat "$suite.key")
  for i in 1 2; do
    ./run.sh "/solution/solve.sh; python3 smoke.py; python3 /private/gate.py $key; cat /sys/fs/cgroup/memory.peak" > "results/$suite$i.log"
    tail -n 2 "results/$suite$i.log" | cut -c1-100
  done
done
for name in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
  ./run.sh "bash /private/a-controls/$name/install.sh; python3 /private/gate.py $(cat dev.key); cat /sys/fs/cgroup/memory.peak" > "results/$name.log"
  tail -n 2 "results/$name.log" | cut -c1-100
done
