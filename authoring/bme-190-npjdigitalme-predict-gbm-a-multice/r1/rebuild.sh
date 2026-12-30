#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
export t=$(realpath ../../tasks/"$id")
python3 set_caps.py
sed 's/MASTER_SEED = 7319462/MASTER_SEED = 912873641/' "$t/tests/b_grader.py" > r1/fresh.py
python3 audit.py
docker build -t "bmebench-a-$id:r1" "$t/environment" >r1/build.log 2>&1
