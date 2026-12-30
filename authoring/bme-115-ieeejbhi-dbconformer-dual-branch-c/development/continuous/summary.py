import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 d=json.loads((Path(__file__).resolve().parents[1]/'results/r1'/name/'results.json').read_text())
 print(name,d['counts'],d['families'])
 cases=d['cases']
 for j in range(13):
    row=[c for c in cases if c['name'].split('/')[0]==('all' if j==12 else str(j)) and 'value' in c]
    if row:print(j,row[0]['family'],*(round(c['value'],8) for c in row))
 print([c['name'] for c in cases if not c['pass'] and 'value' not in c][:30])
