from pathlib import Path
import re
root=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).parent.name
pooled=[.156,.0294,.048,.0265,.1495]
regime=[.238,.082,.0775,.054,.201]
p=root/'tests/scoring.py'
s=p.read_text()
values=iter(pooled+regime)
s=re.sub(r'(": )0\.\d+,',lambda m: m.group(1)+f'{next(values):.4f},',s,count=10)
p.write_text(s)
p=root/'environment/CONTRACT.md'
s=p.read_text()
pairs=iter(zip(pooled,regime))
def update(m):
    x,y=next(pairs)
    return f'| {x:.4f} | {y:.4f} |'
s=re.sub(r'\| 0\.\d+ \| 0\.\d+ \|',update,s)
p.write_text(s)
