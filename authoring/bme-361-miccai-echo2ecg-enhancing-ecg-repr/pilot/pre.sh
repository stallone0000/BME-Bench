#!/bin/bash
a=$(dirname "$(realpath "$0")")
for control in dev strong; do
    command='/solution/solve.sh'
    if [ "$control" = strong ]; then command='bash /controls/strong_competent_baseline.sh'; fi
    "$a/run.sh" "cp /src/*.py .; $command; /tests/test.sh; cat /logs/verifier/reward.txt" >"$a/pre-$control.log" 2>&1
    tail -13 "$a/pre-$control.log"
done
