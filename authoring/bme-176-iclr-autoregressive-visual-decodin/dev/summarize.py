import json,sys
from pathlib import Path
for n in sys.argv[1:]:
    raw=Path(n).read_text()
    if '{\n' not in raw: continue
    d=json.loads(raw[raw.index('{\n'):])
    print(n,d['counts'],d['meta']['elapsed_sec'])
    for k,v in d['families'].items():
        if k.startswith('regime'):
            values=list(v['details'].values())
            print(k,' '.join(f"{w['headroom_pct']:5.2f}" for w in values))
    print('pool',' '.join(f"{w['headroom_pct']:5.2f}" for w in d['meta']['pooled'].values()))
    print([(x['name'],x['detail']) for x in d['cases'] if x['status']=='fail' and not x['name'].startswith(('sla','pooled'))][:6])
