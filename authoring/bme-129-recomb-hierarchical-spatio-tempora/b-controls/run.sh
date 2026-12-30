#!/bin/bash
set -eu
id=bme-129-recomb-hierarchical-spatio-tempora
a=$PWD/authoring/$id
for label in "$@"; do
  dst=$a/blind-NvEHnM/$label
  mkdir -p "$dst"
  docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$a/b-controls:/controls:ro" -v "$dst:/logs/verifier" bmebench-b-$id:verify bash -ec 'bash /controls/install.sh "$1"; /tests/test.sh; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak' bash "$label" >"$dst/log" 2>&1
  cat "$dst/reward.txt"
done
