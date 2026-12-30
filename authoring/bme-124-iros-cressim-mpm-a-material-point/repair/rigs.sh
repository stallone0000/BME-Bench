#!/bin/bash
set -eu
cd "$(dirname "$0")"
for lo in 0 24 48 72 96; do
    hi=$((lo+24))
    until (( $(wc -l <clean1.log) >= hi )); do sleep 2; done
    bash pool.sh rig_batch.py clean1.log $lo $hi >rig$lo.log
done
