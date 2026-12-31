#!/bin/bash
set -eu
a=$(dirname "$0")
for item in "$@"; do
  case $item in
    dev*) setup='bash /solution/solve.sh'; check='bash /tests/test.sh; cat /logs/verifier/reward.txt';;
    fresh*) setup='bash /solution/solve.sh'; check='python3 -I -B /tests/verify.py 605989501 && echo 1.0 || echo 0.0';;
    *) setup="bash /controls/$item.sh"; check='bash /tests/test.sh; cat /logs/verifier/reward.txt';;
  esac
  "$a/trial.sh" "$setup; $check" > "$a/runs/$item.log"
  tail -2 "$a/runs/$item.log"
done
