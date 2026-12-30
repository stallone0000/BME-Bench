from pathlib import Path
import sys,json
for f in sys.argv[1:]:
    p=Path(f)
    if not p.stat().st_size: continue
    r=json.loads(p.read_text())
    print(p.name)
    units=[1,1.75,1,1.35]
    for agg in [list(r['pooled'].values()),list(map(max,zip(*(c['errors'].values() for c in r['cases']))))]:
        print('absolute',*[round(x,6) for x in agg],'in units',*[round(x/u,6) for x,u in zip(agg,units)])
    print('forecast',*[round(c['errors']['forecast'],4) for c in r['cases']])
