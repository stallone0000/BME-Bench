#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
  echo "Running $name"
  ./docker.sh bash /controls/check.sh "${name%[12]}" 2>&1 | tee "$name.log"
done
