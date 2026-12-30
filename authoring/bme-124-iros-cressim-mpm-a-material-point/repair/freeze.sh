#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash pool.sh select_suite.py "$1" >design.log
read -ra ids < <(sed -n 2p design.log)
[[ ${#ids[@]} == 12 && $(head -c3 design.log) == tol ]]
alts=$(printf '%s\n' "${ids[@]}" | awk '$1>=1200' | paste -sd, -)
if [[ -n $alts ]]; then bash pool.sh variants.py "$alts" save >chosen.log; fi
bash export.sh "${ids[@]}"
python3 audit_fixtures.py stress
