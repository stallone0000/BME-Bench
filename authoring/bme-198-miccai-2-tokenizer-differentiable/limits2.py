"""Fix ten engineering budgets in the reference and solver specification."""
import sys,re
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pairs=list(zip(sys.argv[1::2],sys.argv[2::2]))
assert len(sys.argv)==11 and all(0<float(p)<float(w) for p,w in pairs)
c=t/'environment/CONTRACT.md'
s=c.read_text()
v=t/'tests/hidden_reference.py'
r=v.read_text()
for (p,w),name,key in zip(pairs,['Log evidence','Location','Attenuation, windows and exposure','Query sensitivity','Enhancement curve'],['log_evidence','location','attenuation_windows','query_sensitivity','enhancement_curve']):
    s,n=re.subn(r'(?m)^(\| '+name+r' \| [^|]+\| ).*$',lambda m:m[1]+p+' | '+w+' |',s)
    assert n==1
    r,n=re.subn('    "'+key+'": {.*},',f'    "{key}": {{"pooled": {p}, "worst": {w}}},',r)
    assert n==1
c.write_text(s)
v.write_text(r)
