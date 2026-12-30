"""Verify provenance and the frozen, seed-only changes, read-only."""
from pathlib import Path
import hashlib, json, filecmp
here=Path(__file__).resolve().parent
root=here.parents[2]
task=root/'tasks'/here.parent.name
archive=root/'easy-pool'/(here.parent.name+'__round-1')
winner=here/'r1_winner'
evidence=here/'logs/round2'
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def check(base,manifest):
    for line in manifest.read_text().splitlines():
        sig,name=line.split('  ',1)
        assert sig==sha(base/name),name
check(root,winner/'trajectory.sha256')
check(winner/'source',winner/'files.sha256')
check(evidence/'archived',winner/'files.sha256')
check(task,evidence/'freeze.sha256')
for sub in ['clt_infer','src','smoke']:
    old=archive/'environment'/sub
    new=task/'environment'/sub
    assert {p.name:sha(p) for p in old.iterdir()}=={p.name:sha(p) for p in new.iterdir()}
assert sha(archive/'environment/Dockerfile')==sha(task/'environment/Dockerfile')
assert (here/'seeds2.json').read_bytes()!=(here/'calibration/r2a/seeds2.json').read_bytes()
for parent in (here,here/'calibration/r2a'):
    seeds=json.loads((parent/'seeds2.json').read_text())
    assert set(seeds)=={'71501+k','72004','890214+i'}
    for path in (task/'tests').iterdir():
        body=path.read_text()
        for token,v in seeds.items():
            body=body.replace(token,str(v)+token[len(token.split('+')[0]):])
        assert body==(parent/'validation2'/path.name).read_text()
    assert len(list((parent/'validation2').iterdir()))==len(list((task/'tests').iterdir()))
print('PASS source manifest, recovered edits, archive starter identity, task lock, verification code constant across all three seed maps')
