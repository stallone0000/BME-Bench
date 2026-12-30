import json
from pathlib import Path
for p in sorted(Path(__file__).parent.joinpath('logs/r1').glob('*/seed.txt')):
    d=p.parent
    if not (d/'wall_ms').exists():
        print(d.name,'running', 'grader' if (d/'grade.log').exists() else 'worker')
        continue
    r=json.loads((d/'results.json').read_text())
    s=r['summary']
    margins=[100*(1-z['detail']['value']/z['detail']['limit']) for z in r['cases'] if 'limit' in z.get('detail',{}) and 'value' in z.get('detail',{})]
    print(d.name,r['reward'],r['counts']['fail'],(d/'wall_ms').read_text().strip(), s.get('group_limits',{}).get('Y'), (min(margins),max(margins)) if margins else s['audit']['error'])
