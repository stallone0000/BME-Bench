from score import *
import re
import hashlib
root=Path(__file__).resolve().parent
t=root.parents[2]/'tasks'/root.parent.name
old=(root/'frozen/grade.py').read_text()
new=(t/'tests/grade.py').read_text()
pattern=r'zip\(axes,(row|np.mean\(values,0\)),\[([.0-9,]+)\]\)'
assert re.sub(pattern,'',old)==re.sub(pattern,'',new)
for (key,x),(other,y) in zip(re.findall(pattern,old),re.findall(pattern,new),strict=True):
 assert key==other
 assert all(float(a)>=float(b) for a,b in zip(x.split(','),y.split(','),strict=True))
for p in (root/'frozen').iterdir():
 if p.name!='grade.py':
    assert p.read_bytes()==(t/'tests'/p.name).read_bytes()
def verify(path,ref):
 a=results(path)
 b=results(ref)
 assert len(a['cases'])==len(b['cases'])==355
 for c,d in zip(a['cases'],b['cases']):
    for field in ['family','name','value','error']:
        assert c.get(field)==d.get(field)
 print(path,ref,'identical measurements')
for p in ['dev','fresh','blind']:
 verify(p+'1',p+'2')
 verify(p+'1','calibration/'+p+'1')
verify('strong_competent_baseline','frozen_strong')
verify('dev1','run16')
verify('fresh1','val16')
verify('dev1',next((root/'calibration/jobs').glob('native-*/bme-*')))
