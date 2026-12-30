#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
python3 runset.py r1_winner & winner=$!
python3 runset.py dev1 fresh1 & tests1=$!
python3 runset.py dev2 fresh2 & tests2=$!
python3 runset.py strong_competent_baseline decoupled_or_static & controls=$!
wait "$winner"
python3 runset.py nop standalone_bypass smoke
bash check.sh audit
wait "$tests1"
wait "$tests2"
wait "$controls"
