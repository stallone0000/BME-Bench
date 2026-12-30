#!/bin/bash
set -eu
cd "$(dirname "$0")"
for c in "$@"; do bash run.sh "r2/$c" "$c"; done
