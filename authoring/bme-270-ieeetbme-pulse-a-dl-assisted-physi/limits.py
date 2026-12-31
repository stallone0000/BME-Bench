from summary import *
import re

ceilings = {
    "temporal": (.105, .148),
    "spatial": (.086, .116),
    "slope": (.234, .292),
    "activation": (.408, .538),
    "forward": (.0151, .019),
}
assert list(ceilings)==list(limits)
v=t/'tests/verifier.py'
c=t/'environment/CONTRACT.md'
code=v.read_text()
text=c.read_text()
for key,(p,w) in ceilings.items():
    prev=limits[key]
    code,n=re.subn('^    "' + key + '": .*$', f'    "{key}": ({p}, {w}),', code,flags=re.M)
    assert n==1
    before=f'| {prev[0]} | {prev[1]} |'
    assert text.count(before)==1
    text=text.replace(before, f'| {p} | {w} |')
if v.read_text()!=code:
    tmp=v.with_suffix('.tmp')
    tmp.write_text(code)
    tmp.replace(v)
c.write_text(text)
