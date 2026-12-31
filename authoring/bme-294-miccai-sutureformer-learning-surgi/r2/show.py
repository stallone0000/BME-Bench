from pathlib import Path
import sys,json
for f in sorted((Path(__file__).parent/sys.argv[1]).glob('*/results.json')):
    r=json.loads(f.read_text())
    print(f.parent.name, r['reward'],r['elapsed_sec'],r['counts'],r['metrics']['pooled'])
    print('non-score failures',[(x['name'],x['detail']) for x in r['cases'][:27] if not x['passed']])
    m=[(x['detail']['headroom_pct'],x['name']) for x in r['cases'][27:]]
    if m and not any(h==None for h,k in m):
        print(min(m),max(m),[(i,k) for i,k in m if not 15<=i<=24] if r['reward'] else '')
