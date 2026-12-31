#!/bin/bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$here")")
archive="$here/../../../easy-pool/${id}__round-0/environment"
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cd "$temp"
cp "$archive"/{vn_g,scores}.py .
bash -e "$here/replay.sh"
for p in vn_g.py scores.py _profiles.py; do
    cmp "$p" "$here/../a-controls/r0_winner/$p"
    sha256sum "$p"
done
