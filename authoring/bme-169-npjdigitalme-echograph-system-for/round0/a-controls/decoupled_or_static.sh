#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^def posterior/,$d' decoder.py
cat /controls/decoupled_or_static.py >> decoder.py
