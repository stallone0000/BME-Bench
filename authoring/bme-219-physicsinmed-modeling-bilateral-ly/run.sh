#!/bin/bash
# Run one pristine container from the rebuilt environment. Optional third
# argument substitutes only the regime RNG base in a private verifier copy.
set -euo pipefail
cd "$(dirname "$0")"
label=$1
control=$2
seed=${3:-202612300}
[[ "$seed" =~ ^[0-9]+$ ]]
mkdir -p "repair/$label"
repair/docker.sh "$label" bash -ec '
if [[ "$2" == oracle ]]; then
    bash /solution/solve.sh
    python3 smoke.py
else
    bash "/controls/$2.sh"
fi
if [[ "$3" != 202612300 ]]; then
    mkdir -p /tmp/stress
    cp /tests/* /tmp/stress/
    sed -i "s/202612300 + spec/$3 + spec/" /tmp/stress/verify_bme219.py
    grep -Fq "default_rng($3 + spec" /tmp/stress/verify_bme219.py
    sed -i "s|/tests/verify_bme219.py|/tmp/stress/verify_bme219.py|" /tmp/stress/test.sh
    bash /tmp/stress/test.sh
else
    bash /tests/test.sh
fi
cp /logs/verifier/{reward.txt,results.json} "/out/$1/"
cat /sys/fs/cgroup/memory.peak >"/out/$1/peak"
' -- "$label" "$control" "$seed"
python3 - "$label" <<'PY'
import json,sys,pathlib
p=pathlib.Path('repair')/sys.argv[1]
r=json.loads((p/'results.json').read_text())
print(p, (p/'reward.txt').read_text().strip(), r['counts'],r['families'].get('pooled_sla_and_resources'))
PY
