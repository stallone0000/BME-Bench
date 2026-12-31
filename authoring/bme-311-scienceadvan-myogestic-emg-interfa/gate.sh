#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
  controls)
    for c in strong_competent_baseline independent_baseline decoupled_or_static standalone_bypass nop; do
      ./run.sh "$c" dev "$c"
    done;;
  dev|fresh)
    for i in 1 2; do ./run.sh oracle "$1" "$1-$i"; done;;
  original|low-dev|endpoints) ./run.sh oracle "$1" "$1";;
  low-fresh) ./run.sh oracle low-fresh low-fresh-final;;
  *) echo "Unknown suite $1" >&2; exit 2;;
esac
