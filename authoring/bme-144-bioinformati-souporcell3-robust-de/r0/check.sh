#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
for test in "$@"; do
 case "$test" in
   dev*) cmd='bash /solution/solve.sh; bash /tests/test.sh' ;;
   stress*) cmd="bash /solution/solve.sh; mkdir -p /tmp/unseen; cp /tests/*.py /tmp/unseen/; sed -i 's/^SEED = .*/SEED = ${STRESS_SEED:-67330981}/' /tmp/unseen/verify.py; sed 's@/tests/@/tmp/unseen/@g' /tests/test.sh | bash" ;;
   *) cmd="bash /controls/$test/run.sh; bash /tests/test.sh" ;;
 esac
 "$a/run" bash -ec "start=\$SECONDS; $cmd; echo seconds=\$((SECONDS-start)); echo peak=\$(cat /sys/fs/cgroup/memory.peak)" > "$a/results/$test.log" 2>&1
 tail -5 "$a/results/$test.log"
done
