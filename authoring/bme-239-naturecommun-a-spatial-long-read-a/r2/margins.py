import json,sys
for path in sys.argv[1:]:
 d=json.load(open(path+'/results.json'))
 print(path,d['reward'],d['counts'],d['runtime_sec'],d['fatal_error'])
 c=[r for r in d['cases'] if 'headroom_pct' in r]
 if not c: continue
 print('range',min(r['headroom_pct'] for r in c),max(r['headroom_pct'] for r in c))
 for r in c:
    if not 15<=r['headroom_pct']<=24:print(r['name'],round(r['headroom_pct'],3))
