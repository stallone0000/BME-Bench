#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(realpath "$a/../../tasks/$(basename "$a")")
. "$a/config"
mkdir -p "$a/final"
for name in "$@"; do
  extra=()
  case "$name" in
    unseen*) cmd=/solution/solve.sh
      sed 's/8443,21639287/432918,913785/' "$t/tests/grade.R" > "$a/independent.R"
      extra=(-v "$a/independent.R:/tests/grade.R:ro");;
    dev*) cmd=/solution/solve.sh;;
    *) cmd=/controls/$name/run.sh;;
  esac
  run_task "${extra[@]}" "$tag" bash -ec "bash $cmd; bash /tests/test.sh; echo reward=\$(cat /logs/verifier/reward.txt); echo peak=\$(cat /sys/fs/cgroup/memory.peak)" > "$a/final/$name.log" 2>&1
  tail -10 "$a/final/$name.log"
done
