import sys,json
for name in sys.argv[1:]:
    d=json.load(open('results/'+name+'.json'))
    print(name,d['counts'],d.get('reward'))
    for k,m in dict(pooled=d['metrics']['pooled'],**d['metrics']['regimes']).items():
        print(k,*[round(v,6) for v in m.values()])
    for r in d['cases']:
        if r['name']=='wall_time_budget' or (not r['passed'] and 'ceiling' not in r.get('metrics',{})):
            print(r['name'],r['detail'][:200])
