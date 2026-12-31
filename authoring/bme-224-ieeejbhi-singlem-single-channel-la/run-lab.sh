#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ "$2" == fresh-repeat ]]; then
  while docker ps --format '{{.Names}}' | grep -q '^sql-a224-r0_winner-'; do sleep 4; done
fi
exec ./run-r1.sh "$@"
