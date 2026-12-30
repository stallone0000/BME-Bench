from pathlib import Path
import json,runpy,statistics,sys
read=runpy.run_path('read-results.py')['read']
t=Path('../../tasks')/Path.cwd().name
data=[read(n)['summary_metrics'] for n in sys.argv[1:]]
rows={}
for r in data[0]:
    row=[]
    for m in data[0][r]:
        scores=[d[r][m]['value'] for d in data]
        # Place the midpoint at 19.5% reserve, with the pool 1.5 points tighter.
        lim=round((max(scores)+min(scores))/(2*(.820 if r=='Pool' else .805)),6)
        row.append(lim)
        print(r,m,lim,' '.join(f'{100*(1-x/lim):.2f}' for x in scores))
    rows[r]=row
if Path('logs-r2/limits.json').exists():
    raise SystemExit('limits already locked')
Path('logs-r2/limits.json').write_text(json.dumps(rows,indent=2)+'\n')
p=t/'environment/CONTRACT.md'
p.write_text(p.read_text().split('|Capture shift|')[0])
with p.open('a') as f:
    for r,row in rows.items():
        f.write('|'+r+'|'+''.join(f'{v:.6f}|' for v in row)+'\n')
p=t/'tests/generator.py'
s=p.read_text()
pool=rows.pop('Pool')
s=s[:s.index('CEILINGS =')]+f'CEILINGS = {json.dumps(rows,indent=4)}\nPOOL_CEILINGS = {pool}\n\n'+s[s.index('def norm_cdf'):]
p.write_text(s)
