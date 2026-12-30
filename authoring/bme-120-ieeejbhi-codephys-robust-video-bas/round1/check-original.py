import json,hashlib,sys
from pathlib import Path
src=Path(__file__).resolve().parent
a=json.loads((Path(sys.argv[1])/'verifier/results.json').read_text())
b=json.loads((src/'r0-replayed.json').read_text())
assert a['counts']==b['counts']==dict(total=214,**{'pass':214},fail=0)
assert a['cases']==b['cases']
print('Full benchmark cases identical including all numerical values',a['counts'])
def sha(path):
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)
sha(next(Path(sys.argv[1]).rglob('rollout*')))
for file in sorted((src.parent/'a-controls/r0_winner').glob('*.py')):sha(file)
