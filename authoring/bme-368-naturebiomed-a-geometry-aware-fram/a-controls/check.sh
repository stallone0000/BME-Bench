#!/bin/bash
set -eu
case "$1" in
  nop|standalone_bypass) bash "/controls/$1.sh" ;;
  decoupled_or_static|strong_competent_baseline) cp "/controls/$1.py" /workspace/utils/simulation.py ;;
  dev|fresh) /solution/solve.sh; python3 -B smoke.py ;;
  *) exit 2 ;;
esac
if [[ $1 == fresh ]]; then
  mkdir -p /logs/verifier
  python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import grade; sys.exit(0 if grade.main(seed=78446026) else 1)' && echo 1.0 > /logs/verifier/reward.txt || echo 0.0 > /logs/verifier/reward.txt
else
  bash /tests/test.sh
fi
echo "reward $(cat /logs/verifier/reward.txt)"
echo "peak $(cat /sys/fs/cgroup/memory.peak)"
