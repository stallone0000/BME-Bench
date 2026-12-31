from pathlib import Path
import re, hashlib
base=Path(__file__).resolve().parent
a=base.parent
t=a.parents[1]/'tasks'/a.name
doc=t/'environment/CONTRACT.md'
ver=t/'tests/verify_bme303.py'
s=doc.read_text()
v=(base/'original/verify_bme303.py').read_text()
values=[
 [0.0262,0.0286,0.0618,0.0111,0.0599,0.0410],
 [0.0520,0.0580,0.0975,0.0143,0.1000,0.0590]]
for k,block in enumerate(['POOLED_CEILINGS','REGIME_CEILINGS']):
    old=v.split(block+' = {')[1].split('}')[0]
    vals=re.findall(r'\d\.\d{4}',old)
    assert len(vals)==6
    replacements=iter(values[k])
    new=re.sub(r'\d\.\d{4}', lambda _: f'{next(replacements):.4f}', old)
    v=v.replace(old,new)
it=iter(zip(*values))
def row(m):
    x,y=next(it)
    return f'| {x:.4f} | {y:.4f} |'
s,n=re.subn(r'\| \d\.\d{4} \| \d\.\d{4} \|',row,s)
assert n==6
doc.write_text(s)
tmp=ver.with_suffix('.new')
tmp.write_text(v)
tmp.replace(ver)
