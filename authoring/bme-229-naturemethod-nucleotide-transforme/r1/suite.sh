#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p "$1"
cp ../../../tasks/$(basename "$(realpath ..)")/tests/* "$1/"
sed -i "s/^OFFSET = .*/OFFSET = $2/" "$1/regimes.py"
