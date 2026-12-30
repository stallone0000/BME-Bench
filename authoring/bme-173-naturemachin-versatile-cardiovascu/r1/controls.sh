#!/bin/bash
set -eu
cd "$(dirname "$0")"
for control in "$@"; do
  bash check.sh "$control" >"logs/$control.log" 2>&1
  tail -n 8 "logs/$control.log"
done
