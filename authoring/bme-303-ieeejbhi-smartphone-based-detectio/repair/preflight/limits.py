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
 [0.0252,0.0278,0.0586,0.0110,0.0610,0.0415],
 [0.0550,0.0600,0.0910,0.0141,0.1010,0.0585]]
for k,block in enumerate(['POOLED_CEILINGS','REGIME_CEILINGS']):
    old=v.split(block+' = {')[1].split('}')[0]
    vals=re.findall(r'\d\.\d{4}',old)
    assert len(vals)==6
    new=old
    for val,alt in zip(vals,values[k]):
        new=new.replace(val,f'{alt:.4f}')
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
