import sys,json
from pathlib import Path
for label in sys.argv[1:]:
    d=json.loads(Path(__file__).with_name(label+'.json').read_text())
    print(label,d.get('runtime_sec'),d.get('reward'))
    for r in d['cases']:
        if 'max_peak' in r: print(r['family'], round(r['max_peak'],4),r['failures'][:1])
        if r['family']=='execution':print(r)
    for k in d['families']:
        vals=[q for q in d['cases'] if q['family']==k and 'value' in q]
        if vals: print(k,' '.join('%.7f'%q['value'] for q in vals),' '.join('%.2f'%q['headroom_pct'] for q in vals))
