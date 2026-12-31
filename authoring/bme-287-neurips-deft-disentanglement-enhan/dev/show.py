import json,sys
for p in sys.argv[1:]:
    o=json.load(open(p))
    print(p,o['counts'])
    for c in o['cases']:
        if 'metrics' in c:print(c['name'].ljust(28),*['%.5f'%x for x in c['metrics'].values()])
        elif not c['passed']:print(c['detail'])
    for k,x in o['metrics'].items():
        print(k,x['mean'],x['max'],x['mean_headroom_pct'],x['single_headroom_pct'])
