#!/bin/bash
set -eu
cd /workspace
here="$(dirname "$(realpath "$0")")"
sed -i '/^def identify(/,$d' column.py
sed -i '/^def replay(/,$d' network.py
cat "$here/inverse.py" >> column.py
cat "$here/connect.py" >> network.py
