#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
t=${PWD##*/}
T="$(realpath ../../tasks/$t)"
( cd "$T"; sha256sum -c "$OLDPWD/r1/frozen.sha256" )
for suite in revised unseen; do
  if [[ $suite = revised ]]; then src=$T/tests; else src=$(python3 validate.py "$suite"); fi
  ./r1run.sh oracle "$suite-$1" "$src"
done
