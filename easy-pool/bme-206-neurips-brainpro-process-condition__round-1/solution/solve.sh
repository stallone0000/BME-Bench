#!/bin/sh
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
sed -i '/^    # Extension point/,$d' spatial.py
cat "$src/inverse.inc" >> spatial.py
