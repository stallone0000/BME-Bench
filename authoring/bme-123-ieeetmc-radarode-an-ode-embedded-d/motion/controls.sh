#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
for c in "$@"; do
  while ! grep -q verifier_s "$c/log"; do sleep 3; done
  mv "$c" serial/
  bash run.sh "$c" "$c"
done
