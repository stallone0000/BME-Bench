set -eu
id=bme-102-miccai-fusion-e2pulse-a-multimodal
b=$PWD/authoring/$id/b-controls
mkdir -p "$b/partial"
docker run --rm --network none --memory 3g --cpus 2 -v "$b:/private:ro" -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$b/partial:/logs/verifier" blind102 bash -ec '
python3 /private/control.py strong
sed -i "/^def solve(pair):/a\    solve.calls=getattr(solve, \"calls\", 0)+1\n    if solve.calls==2: raise ValueError" classic.py
cp -r /hidden /tests
bash /tests/test.sh'
python3 - "$b" <<'PY'
import json,sys
from pathlib import Path
def read(name):
    return json.loads((Path(sys.argv[1])/name/'results.json').read_text())
partial=read('partial')
assert partial['traversal']['missing']==1 and partial['counts']['total']==140
unavailable=0
for c,base in zip(partial['cases'],read('strong')['cases'],strict=True):
    if c['name']=='21116':
        assert c['error']=='condition: ValueError' and not c['pass']
    elif c['family'] in ('tachycardia','pooled') and 'value' in c:
        assert c['value'] is None and not c['pass'] and c['missing_records']==1
        unavailable+=1
    else:
        assert c==base
assert unavailable==12
print('One failed condition, 12 unavailable metrics, 127 checks identical to strong.')
PY
