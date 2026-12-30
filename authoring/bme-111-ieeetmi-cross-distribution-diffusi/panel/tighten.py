from pathlib import Path
from score import axes
import sys
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
g=(a/'panel/frozen/grade.py').read_text()
doc=(a/'panel/before.md').read_text()
for name,vals in zip(axes,sys.argv[1:],strict=True):
 row=next(l for l in doc.splitlines() if l.startswith('| '+name.capitalize()+' |'))
 old=row.split('|')[3:5]
 new=vals.split(',')
 for v,w in zip(old,new,strict=True):
    original=v.strip().lstrip('0')
    assert g.count(original)==1 and float(w)/1e6<=float(v)+1e-12
    val=f'{int(w)/1e6:.6f}'
    g=g.replace(original,val[1:])
    doc=doc.replace(v,' '+val+' ')
(t/'tests/grade.py').write_text(g)
(t/'environment/CONTRACT.md').write_text(doc)
