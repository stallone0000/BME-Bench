from pathlib import Path
import ast, json, sys, tomllib, hashlib
r=Path(__file__).resolve().parent
a=r.parent
t=r.parents[2]/'tasks'/r.parent.name
seed=(r/'fresh_seed').read_text().strip()
for p in (t/'tests').iterdir():
    assert (r/'fresh'/p.name).read_text()==p.read_text().replace('279200000',seed)
assert set(p.name for p in (r/'fresh').iterdir())==set(p.name for p in (t/'tests').iterdir())
for line in (r/'freeze.sha256').read_text().splitlines():
    h,fn=line.split('  ')
    assert hashlib.sha256((t/fn).read_bytes()).hexdigest()==h
for p in (r/'original-tests').iterdir():
    assert p.read_bytes()==(r.parents[2]/'easy-pool'/(a.name+'__round-1')/'tests'/p.name).read_bytes()
def val(k):
    return next(ast.literal_eval(n.value) for n in ast.parse((t/'tests/verify.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id==k)
text=(t/'environment/CONTRACT.md').read_text()
for group,row in val('LIMITS').items():
    assert ''.join(row)=='EQACPD' and '| '+' | '.join(map(str,row.values()))+' |' in text
assert val('PEAK_MEM_MIB_LIMIT')==304 and val('TRIPLETS_PER_REGIME')==256
assert tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']==900
assert '304 MiB' in text and '900 seconds' in text and '256 triplets' in text
print('Release digest, archived suite, seed-only holdout diff, 30 thresholds and budgets verified')
