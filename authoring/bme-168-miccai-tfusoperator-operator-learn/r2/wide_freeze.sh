#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 locks.py wide wideB wideC wideD wideE fourth-freeze/fresh1 fifth-freeze/fresh1 | tee locks.log
python3 contract.py
bash build.sh > build.log 2>&1
python3 audit.py
python3 freeze.py validation
cat validation.seed
bash run_matrix.sh validation | tee matrix.log
