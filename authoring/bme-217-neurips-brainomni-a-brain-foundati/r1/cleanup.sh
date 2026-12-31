#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$(realpath ..)")
image="bmebench-a-$id:r1"
test -z "$(docker ps -aq --filter ancestor="$image")"
docker rmi -f "$image" || true
if docker image inspect "$image" >/dev/null 2>&1; then exit 1; fi
test -z "$(docker ps -aq --filter name=sql-217-)"
echo "No task containers or Round 1 tag remain."
