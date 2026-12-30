#!/bin/bash
set -eu
id=bme-120-ieeejbhi-codephys-robust-video-bas
here=$(realpath "$(dirname "$0")")
for name in "$@"; do
  docker run --rm --network none --cpus 2 --memory 4096m -v "$PWD/tasks/$id/tests:/blind:ro" -v "$here/$name:/impl:ro" bmebench-b-$id:verify bash -ec '
    cp -r /blind /tests
    if test -f /impl/solve.sh; then bash /impl/solve.sh; fi
    bash /tests/test.sh
    cat /logs/verifier/results.json' > "$here/$name.json"
  head -6 "$here/$name.json"
done
