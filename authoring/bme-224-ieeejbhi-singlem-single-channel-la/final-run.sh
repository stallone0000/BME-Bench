#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=../../tasks/$id
docker build -t "bmebench-a-$id:r2" "$task/environment" 2>&1 | tee results/r2/build.log
python3 audit.py
./run-r2.sh smoke smoke
./run-r2.sh oracle fresh "$(cat fresh-r2.seed)"
python3 validate_r2.py fresh
./run-r2.sh strong_competent_baseline strong_competent_baseline
python3 validate_r2.py strong_competent_baseline
