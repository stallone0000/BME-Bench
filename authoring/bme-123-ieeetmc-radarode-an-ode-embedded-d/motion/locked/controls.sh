#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
for c in "$@"; do bash run.sh "$c" "$c"; done
