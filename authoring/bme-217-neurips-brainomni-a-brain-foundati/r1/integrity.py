import ast,hashlib,json,re,sys
from pathlib import Path
r=Path(__file__).resolve().parent
a=r.parent
root=a.parents[1]
t=root/'tasks'/a.name
old=root/'easy-pool'/(a.name+'__round-0')
for name in ('codec','spatial','device','losses','run'):
    fn='environment/'+name+'.py'
    assert (old/fn).read_bytes()==(t/fn).read_bytes()
for name in ('codec','spatial'):
    text=(r/'replay'/(name+'.py')).read_text()
    inc=text.split('    # BEGIN EDIT\n')[1].split('    # END EDIT\n')[0]
    assert inc==(a/'a-controls/r0_winner'/(name+'.inc')).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() in (r/'r0_winner.log').read_text()
for f in (t/'solution').glob('*.inc'):
    ast.parse('class Module:\n'+f.read_text())
grader=(t/'tests/grade.py').read_text()
vals={k.targets[0].id:ast.literal_eval(k.value) for k in ast.parse(grader).body if isinstance(k,ast.Assign) and k.targets[0].id in ('THRESH_POOLED','THRESH_REGIME','REPEATS')}
assert vals['REPEATS']==10
rows=[l.split('|') for l in (t/'environment/CONTRACT.md').read_text().splitlines() if l.startswith(('| RMS','| MAE'))]
for col,key in enumerate(('THRESH_POOLED','THRESH_REGIME'),2):
    assert list(vals[key].values())==[float(row[col]) for row in rows]
for f in (t/'tests').iterdir():
    assert (r/'unseen'/f.name).read_text()==f.read_text().replace('940117','67050089').replace('942117','67052089')
for f in (t/'environment').iterdir():
    assert f.is_file() and not f.is_symlink()
for l in (r/'freeze.sha256').read_text().splitlines():
    chk,f=l.split()
    assert hashlib.sha256((t/f).read_bytes()).hexdigest()==chk
print('Starter parity, replay, all ten limits, seed-only holdout and full task digests verified.')
