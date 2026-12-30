#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(realpath "$a/../../tasks/$(basename "$a")")
. "$a/config"
mkdir -p "$a/results"
for name in "$@"; do
  extra=()
  case "$name" in
    unseen*) cmd=/solution/solve.sh
      sed 's/set.seed(8443)/set.seed(21639287)/' "$t/tests/grade.R" > "$a/unseen.R"
      extra=(-v "$a/unseen.R:/tests/grade.R:ro");;
    dev*) cmd=/solution/solve.sh;;
    *) cmd=/controls/$name/run.sh;;
  esac
  run_task "${extra[@]}" "$tag" bash -ec "bash $cmd; bash /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); echo peak=\$(cat /sys/fs/cgroup/memory.peak)" > "$a/results/$name.log" 2>&1
  tail -10 "$a/results/$name.log"
done
