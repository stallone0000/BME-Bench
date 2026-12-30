#!/bin/bash
set -eu
bash /controls/r0_winner/install.sh
sed -n '/^def dispatch/,$p' /solution/history.py >> /workspace/run_small_filtering.py
