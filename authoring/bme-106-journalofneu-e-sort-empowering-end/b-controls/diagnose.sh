#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=$(realpath "../../../tasks/$(basename "$(dirname "$PWD")")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/log"
cp -r "$t/tests" "$tmp/diagnostic"
sed -i 's/shape\*weights$/shape*weights*(k%2==0)/' "$tmp/diagnostic/sessions.py"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/environment:/public:ro" -v "$t/solution:/solution:ro" -v "$tmp/diagnostic:/diagnostic:ro" -v "$tmp/log:/logs/verifier" bmebench-base-neuro-signal:arm64 bash -c 'mkdir -p /workspace; cp -r /public/. /workspace/; cp -r /diagnostic /tests; bash /solution/solve.sh && bash /tests/test.sh'
cat "$tmp/log/results.json" > no-common.json
