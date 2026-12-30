#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^def infer/,$d' inverse.py
cat /controls/decoupled_or_static/inverse.py >> inverse.py
