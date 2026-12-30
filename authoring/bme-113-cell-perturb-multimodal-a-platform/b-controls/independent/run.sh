#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=../../../../tasks/bme-113-cell-perturb-multimodal-a-platform
for c in bypass static competent; do
  mkdir -p "$c/logs"
  docker run --network none --rm --cpus 2 --memory 4g -v "$PWD/$task/environment:/public:ro" -v "$PWD/$task/tests:/tests:ro" -v "$PWD/$c:/control:ro" -v "$PWD/$c/logs:/logs/verifier" -w /workspace bmebench-base-compbio-gpu:arm64 bash -ec '
  cp -r /public/. .
  if test -f /control/analyze.py; then python3 /control/analyze.py; else cp /control/*.py processing/; fi
  bash /tests/test.sh' >"$c/run.log" 2>&1
  cat "$c/logs/reward.txt"
done
