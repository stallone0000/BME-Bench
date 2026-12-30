#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
for c in nop standalone_bypass b_strong; do
  mv "$c" calibration2/
  bash run.sh "$c" "$c"
done
