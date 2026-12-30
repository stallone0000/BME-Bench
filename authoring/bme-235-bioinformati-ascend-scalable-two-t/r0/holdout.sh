#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(realpath "$a/../../tasks/$(basename "$a")")
. "$a/config"
mkdir -p "$a/final"
for name in "$@"; do
  extra=()
  case "$name" in
    holdout*) cmd=/solution/solve.sh
      sed 's/8443,21639287/7835104,2931713/' "$t/tests/grade.R" > "$a/holdout.R"
      extra=(-v "$a/holdout.R:/tests/grade.R:ro");;
    dev*) cmd=/solution/solve.sh;;
    *) cmd=/controls/$name/run.sh;;
  esac
  run_task "${extra[@]}" "$tag" bash -ec "bash $cmd; bash /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); echo peak=\$(cat /sys/fs/cgroup/memory.peak)" > "$a/final/$name.log" 2>&1
  tail -10 "$a/final/$name.log"
done
