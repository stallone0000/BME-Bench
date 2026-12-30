#!/bin/bash
set -eu
cd /workspace
/solution/solve.sh
cp ecg_functions.py /tmp/saved.py
cp electrophysiology_functions.py /tmp/ep.py
for variant in wrong_clock reversed_limb nonfinite unsafe; do
    cp /tmp/ep.py electrophysiology_functions.py
    cp /tmp/saved.py ecg_functions.py
    case $variant in
        wrong_clock) sed -i "s/side='right'/side='left'/" ecg_functions.py ;;
        reversed_limb) sed -i 's/body\[0\]-body\[1\]/body[1]-body[0]/' ecg_functions.py ;;
        nonfinite) sed -i 's/return d, np.clip/return d*np.nan, np.clip/' electrophysiology_functions.py ;;
        unsafe) sed -i 's/return d, np.clip/return d, -np.clip/' electrophysiology_functions.py ;;
    esac
    bash /tests/test.sh > /tmp/failure 2>&1
    echo "$variant $(cat /logs/verifier/reward.txt) $(tail -1 /tmp/failure)"
    test "$(cat /logs/verifier/reward.txt)" = 0.0
done
