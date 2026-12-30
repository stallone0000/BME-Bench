#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
cd "$a"
d=$(dirname "$(dirname "$a")")/tasks/${a##*/}
python3 calibrate2.py
bash freeze2.sh
bash handoff2.sh
python3 audit.py
docker build -t bmebench-a-${a##*/}:r2 "$d/environment" >build-final2.log 2>&1
