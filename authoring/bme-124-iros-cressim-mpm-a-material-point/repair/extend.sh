#!/bin/bash
set -eu
cd "$(dirname "$0")"
for lo in 0 24 48; do
    hi=$((lo+24))
    until (( $(wc -l <clean2.log) >= hi )); do sleep 2; done
    bash pool.sh rig_batch.py clean2.log $lo $hi >rig$((120+lo)).log
done
