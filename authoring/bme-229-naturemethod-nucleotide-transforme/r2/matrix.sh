#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in "$@"; do
 case "$name" in
  dev_*) ./run.sh "$name" /solution/solve.sh ;;
  val_*) ./run.sh "$name" /solution/solve.sh validation ;;
  *) ./run.sh "$name" /controls/"$name".sh ;;
 esac
done
