#!/bin/bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
a=$(dirname "$(dirname "$d")")
id=$(basename "$a")
for f in "$@"; do
 mkdir -p "$d/$f/logs"
 docker run --rm --network none --cpus 2 --memory 4g -v "$a/../../tasks/$id/tests:/source:ro" -v "$d/$f:/control:ro" -v "$d/$f/logs:/logs" bmebench-b-$id:verify bash -ec 'cp -r /source /tests; cp /control/*.py /workspace; /tests/test.sh; chmod 755 /logs/verifier; chmod 644 /logs/verifier/*'
 echo "$f $(cat "$d/$f/logs/verifier/reward.txt")"
done
