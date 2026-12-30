#!/bin/bash
set -eu
cd /workspace
sed -i '/^# Extension point/,$ { /^# Extension point/!d; }' run_small_filtering.py utils.py
cat /controls/history.py >>run_small_filtering.py
echo "USE_READS = $1" >>utils.py
cat /controls/{emission,tree}.py >>utils.py
