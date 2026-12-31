#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for tag in dev1 dev2 unseen1 unseen2 strong bypass static archive nop smoke bstrong; do
    while [[ ! -f results/$tag/end.txt ]]; do sleep 3; done
done
until grep -q 'Reward\|Mean\|reward' native-oracle.log 2>/dev/null; do sleep 3; done
./run.sh oracle unseen3 "$PWD/unseen"
python3 verify.py unseen3
if python3 -c "from verify import receipt; exit(int(min(receipt(tag)['elapsed_sec'] for tag in ['dev1','dev2'])<=120))"; then
  ./run.sh oracle dev3
  python3 verify.py dev3
fi
