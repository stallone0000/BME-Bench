#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh python3 /study/select_suite.py "$1" >design.log
head -3 design.log
read -ra ids < <(sed -n 2p design.log)
[[ ${#ids[@]} == 12 && $(head -c3 design.log) == tol ]]
alts=$(printf '%s\n' "${ids[@]}" | awk '$1>=1200' | paste -sd, -)
if [[ -n $alts ]]; then bash run.sh python3 /study/variants.py "$alts" save >chosen.log; fi
bash run.sh python3 /study/export.py /study/pool "${ids[@]}"
(cd ../unseen; sha256sum *) >../unseen.sha256
python3 ../../repair/audit_fixtures.py ../unseen
