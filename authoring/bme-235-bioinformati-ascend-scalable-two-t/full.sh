#!/bin/bash
set -eu
. "$(dirname "$(realpath "$0")")/config"
for name in "$@"; do
  extra=()
  case "$name" in
    calibrate*|unseen*) cmd=/solution/solve.sh
      seed=938724451L; if [[ "$name" == calibrate* ]]; then seed=18400211L; fi
      sed "s/75321641L/$seed/" "$t/tests/gen_suite.R" > "$a/r1/$name.R"
      extra=(-v "$a/r1/$name.R:/tests/gen_suite.R:ro");;
    dev*|pilot*) cmd=/solution/solve.sh;;
    *) cmd=/controls/$name/run.sh;;
  esac
  log="$a/r1/$name"
  run_task -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" "${extra[@]}" "$tag" bash -ec "
    { bash $cmd; Rscript --vanilla smoke.R; bash /tests/test.sh
      echo reward=\$(cat /logs/verifier/reward.txt)
      echo peak=\$(cat /sys/fs/cgroup/memory.peak); } >&2
    cat /logs/verifier/results.json" >"$log.json" 2>"$log.log"
  tail -8 "$log.log"
done
