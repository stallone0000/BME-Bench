from pathlib import Path
from metrics import rows
p=Path(__file__).resolve().parent
t=p.parents[2]/'tasks'/p.parent.name
data=[rows(x) for x in ['final_dev','final_fresh','fresh2','fresh3']]
changes={}
for i,j,old,new in [(1,1,.0173,.0171),(3,1,.0229,.0222),(4,1,.0211,.0205),(4,2,.037,.038),(3,2,.0391,.0399)]:
    val=[d[i][j] for d in data]
    print(i,j,min(val),max(val),[round(100*(1-x/new),2) for x in val])
    assert min(val)>=.76*new and max(val)<=.85*new
    changes[f'{old:.4f}']=f'{new:.4f}'
for f in ['tests/verify.py','environment/CONTRACT.md']:
    path=t/f
    s=path.read_text()
    for old,new in changes.items():
        assert s.count(old)==1
        s=s.replace(old,new)
    path.write_text(s)
