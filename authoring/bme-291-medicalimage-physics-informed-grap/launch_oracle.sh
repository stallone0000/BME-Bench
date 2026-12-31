#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c freeze-r2.sha256
for i in 1 2; do
 if [ "$1" = dev ]; then
   ./run.sh oracle dev"$i"
 else
   ./run.sh oracle fresh"$i" "$(cat validation.seed)"
 fi
done
