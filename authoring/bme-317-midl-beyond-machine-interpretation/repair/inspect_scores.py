import ast,json
from pathlib import Path
path=Path(__file__).resolve().parent
src=path.parents[2]/'tasks'/path.parent.name/'tests/b_grade.py'
limits={a.targets[0].id:ast.literal_eval(a.value) for a in ast.parse(src.read_text()).body if isinstance(a,ast.Assign) and a.targets[0].id.endswith('_LIMITS')}
def margins(scores,limits):
    return [round((scores[k]/v-1)*(100 if op=='>=' else -100),3) for k,(op,v) in limits.items()]
for p in sorted(path.glob('*/results.json')):
    r=json.loads(p.read_text())
    print(p.parent.name,r['reward'],r['counts'],r['elapsed_sec'])
    if len(r['sites'])==12:
        w={k:(max if op=='<=' else min)(s['scores'][k] for s in r['sites']) for k,(op,v) in limits['SITE_LIMITS'].items()}
        print('pooled',margins(r['pooled'],limits['POOLED_LIMITS']))
        print('worst ',margins(w,limits['SITE_LIMITS']),list(w.values()))
        if not r['reward']:
            print('site misses',[sum(v<0 for v in row) for row in zip(*(margins(s['scores'],limits['SITE_LIMITS']) for s in r['sites']))])
    else:print(r.get('fatal_error'))
