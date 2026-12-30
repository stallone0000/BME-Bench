"""Freeze inclusive limits from the full unrounded pilot once, before controls."""
from pathlib import Path
import json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
rows={}
for item in json.loads((a/'pilot/r1.log').read_text().splitlines()[-1])['cases'][24:]:
    family=item['family']
    rows.setdefault(family,[]).append(item['error']/(.83 if family=='Pooled' else .79))
assert len(rows)==13 and all(len(row)==6 for row in rows.values())
(t/'tests/limits.txt').write_text(''.join(k+' '+' '.join(f'{x:.4f}' for x in row)+'\n' for k,row in rows.items()))
