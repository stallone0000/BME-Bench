#!/bin/bash
set -eu
bash /solution/solve.sh
python3 -B /controls/check_final.py confirm_check
