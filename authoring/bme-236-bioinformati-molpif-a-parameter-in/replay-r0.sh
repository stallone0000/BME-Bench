#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
bash "$a/run-r1.sh" replay 'bash /controls/r0_winner/solve.sh; bash /private/round0/archived-tests/test.sh'
python3 - "$a" <<'PY'
from pathlib import Path
import json,sys
a=Path(sys.argv[1])
old,new=[json.loads((a/x).read_text()) for x in ['round0/harbor-winner.json','logs/r1/replay/results.json']]
assert old['reward']==new['reward']==1.
for key in ['pooled','group_means','max_mass_abs_err','max_bonds_abs_err']:
    assert old['summary'][key]==new['summary'][key],key
print('Archived replay agrees with Harbor in all group and pooled values and probability maxima.')
PY
