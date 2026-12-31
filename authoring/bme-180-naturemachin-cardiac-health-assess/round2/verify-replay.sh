#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
w=$PWD/../a-controls/r1_winner
dir=$(mktemp -d)
trap 'rm -r "$dir"' EXIT
cp -r ../../../easy-pool/bme-180-naturemachin-cardiac-health-assess__round-1/environment/network "$dir/"
cd "$dir"
bash "$w/edits.sh"
sha256sum -c "$w/SHA256SUMS"
