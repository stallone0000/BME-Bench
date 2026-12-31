"""Apply tighter limits. Leave the hidden generator and comparison logic untouched."""
from pathlib import Path
import json, re, ast
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'environment/CONTRACT.md'
v=t/'tests/run_verifier.py'
source=(a/'repair/original_verifier.py').read_text()
doc=(a/'repair/original-contract.md').read_text()
assert v.read_text()==source and p.read_text()==doc
limits=next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.AnnAssign) and n.target.id=='CEILINGS')
scores=(a/'results/repair/suppress.txt').read_text().splitlines()
for (scope,axes),row in zip(limits.items(),scores,strict=True):
    old=[f'{x:.4f}' for x in axes.values()]
    new=[f'{min(x,float(y)/.79):.4f}' for x,y in zip(axes.values(),row.split(),strict=True)]
    doc=doc.replace('| '+scope+' | '+' | '.join(old)+' |','| '+scope+' | '+' | '.join(new)+' |')
    for metric,x,y in zip(axes,old,new,strict=True):
        k=source.index('    "'+scope+'": {')
        name='        "'+metric+'": '
        pos=source.index(name+x,k)+len(name)
        source=source[:pos]+y+source[pos+len(x):]
        axes[metric]=float(y)
(a/'repair/ceilings.json').write_text(json.dumps(limits,indent=2)+'\n')
tmp=a/'repair/new_verifier.py'
tmp.write_text(source)
tmp.replace(v)
p.write_text(doc)
