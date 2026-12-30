from pathlib import Path
from hashlib import sha256
d=Path(__file__).resolve().parent
a=d.parent
t=a.parents[1]/'tasks'/a.name
before=dict(reversed(x.split('  ')) for x in (d/'precalibration.sha256').read_text().splitlines())
after=dict(reversed(x.split('  ')) for x in (d/'frozen.sha256').read_text().splitlines())
print('Changed after calibration:',[k for k,v in before.items() if after[k]!=v])
for p in (t/'environment').glob('*'):
    assert p.name=='CONTRACT.md' or sha256(p.read_bytes()).hexdigest()==before['environment/'+p.name]
old=(d/'pilot/CONTRACT.md').read_text().splitlines()
new=(t/'environment/CONTRACT.md').read_text().splitlines()
diffs=[(x,y) for x,y in zip(old,new,strict=True) if x!=y]
assert len(diffs)==7
tight=0
for x,y in diffs:
    k,*v=x.strip('|').split('|')
    kk,*vv=y.strip('|').split('|')
    assert k==kk
    for oldcap,cap in zip(v,vv,strict=True):
        assert float(cap)<=float(oldcap)
        tight+=float(cap)<float(oldcap)
print(tight,'caps reduced,',35-tight,'unchanged')
