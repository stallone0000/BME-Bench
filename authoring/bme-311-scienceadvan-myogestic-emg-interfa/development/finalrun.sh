#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p prefreeze
case "$1" in
  dev|fresh)
    while ! grep -q '^peak ' "$1-2.log"; do sleep 2; done
    mv "$1"-*.log prefreeze/
    ./gate.sh "$1";;
  strong_competent_baseline|standalone_bypass)
    while ! grep -q '^peak ' "$2.log"; do sleep 2; done
    for control in "$1" "$2"; do
      mv "$control.log" prefreeze/
      ./run.sh "$control" dev | tee "$control.log"
    done;;
esac
