from pathlib import Path
import sys,json
for name in sys.argv[1:]:
 d=json.loads((Path('logs')/name/'results.json').read_text())
 print(name,d['elapsed_sec'],d['reward'],d['counts'])
 for k in ('G01','G02','G03','G04','pooled'):
    hr={c['name']:c['headroom_pct'] for c in d['cases'] if c['name'].startswith(k+'_') and 'headroom_pct' in c}
    print(k,[v for v in hr.values()],' ',[n for n,v in hr.items() if v<15 or v>24])
