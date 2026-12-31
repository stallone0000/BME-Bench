#!/bin/bash
set -eu
cd /workspace
for kind in nan shape modified; do
  cp /controls/decoupled_or_static.py utils/simulation.py
  case $kind in
    nan) sed -i 's/return y, W,/return y * np.nan, W,/' utils/simulation.py ;;
    shape) sed -i 's/return y, W,/return y[:, 1:], W,/' utils/simulation.py ;;
    modified) printf '\n# engine change\n' >> utils/inverse.py ;;
  esac
  bash /tests/test.sh > /tmp/validation.log 2>&1
  test "$(cat /logs/verifier/reward.txt)" = 0.0
  echo "$kind rejected with 0.0"
  tail -5 /tmp/validation.log
done
