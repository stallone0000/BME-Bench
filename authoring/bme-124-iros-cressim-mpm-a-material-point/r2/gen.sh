#!/bin/bash
source "$(dirname "$0")/env.sh"
mkdir -p "$here/$1"
run_container -v "$here/generator:/tests:ro" -v "$here/$1:/out" -e OUT=/out -e PANEL_SEED="$2" "$img" bash /tests/generate.sh | tee "$here/$1.gen"
(cd "$here/$1"; sha256sum *.json) > "$here/$1.sha256"
