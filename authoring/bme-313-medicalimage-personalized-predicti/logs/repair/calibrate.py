from pathlib import Path
import sys,re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
p=t/'tests/verify_suite.py'
q=t/'environment/CONTRACT.md'
s=p.read_text()
c=q.read_text()
numbers=sys.argv[1:]
assert len(numbers)==10
rows=[l for l in c.splitlines() if l.startswith(('| Spread balance |','| Origin |','| Early density |','| Visibility |','| Infiltration |'))]
for i,row in enumerate(rows):
    old=row.split('|')
    new=old.copy()
    for j in range(2):
        name=['spread_balance','origin_mm','early_density','visibility','infiltration'][i]
        item=numbers[i+j*5]
        assert float(item)>0
        new[3+j]=' '+item+' '
        key=f'"{name}": {old[3+j].strip()},'
        assert key in s
        s=s.replace(key,f'"{name}": {item},')
    c=c.replace(row,'|'.join(new))
p.write_text(s)
q.write_text(c)
