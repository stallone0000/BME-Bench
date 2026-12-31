#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p evidence
export LC_ALL=C
for mode in "$@"; do
  command="bash /controls/$mode.sh"
  case "$mode" in
    dev*|fresh*) command='bash /solution/solve.sh && python3 smoke.py' ;;
  esac
  suite=()
  if [[ $mode == fresh* ]]; then
    sed 's/^SEED = .*/SEED = 410729353/' "../../tasks/${PWD##*/}/tests/grade.py" >stress.py
    suite=(-v "$PWD/stress.py:/tests/grade.py:ro")
  fi
  echo "$mode"
  EXTRA="${suite[*]}" bash run.sh bash -ec "$command
    bash /tests/test.sh
    echo reward \$(cat /logs/verifier/reward.txt)
    echo bytes \$(cat /sys/fs/cgroup/memory.peak)
  " > "evidence/$mode.log" 2>&1 || { cat "evidence/$mode.log"; exit 1; }
  tail -6 "evidence/$mode.log"
done
