#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t="$here/../../../tasks/bme-111-ieeetmi-cross-distribution-diffusi"
docker run --rm --network none --memory 4g --cpus 2 -v "$here/hang.py:/hang.py:ro" -v "$t/environment:/starter:ro" -v "$t/tests:/source:ro" bmebench-base-imaging-gpu:arm64 bash -ec '
  cp -r /source /tests
  mkdir -p /workspace; cp /starter/* /workspace/
  cp /hang.py /workspace/leapCT.py
  /tests/test.sh &
  grader=$!
  for i in {1..200}; do
    if pgrep -f "^/.*python3 -IB worker.py" >/dev/null; then break; fi
    sleep .1
  done
  kill -TERM "$(pgrep -x timeout | tail -1)"
  wait $grader
  ! pgrep -f "^/.*python3 -IB worker.py" >/dev/null
  cat /logs/verifier/reward.txt >&2
  cat /logs/verifier/results.json
' >"$here/timeout.json" 2>"$here/timeout.log"
