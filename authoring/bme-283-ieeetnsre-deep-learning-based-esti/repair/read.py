import sys,json
for path in sys.argv[1:]:
 d=json.load(open(path))
 r=d.get('metrics') or [list(x.values()) for x in d.get('regimes',{}).values()]
 if not r:
    print(d['counts'],[x['detail'] for x in d['cases'] if not x['passed']][:3])
    continue
 for i,x in enumerate(r): print(i+1,*[round(v,4) for v in x])
 print(path,d.get('counts'),d.get('walk_runtime_sec',d.get('elapsed')))
 for x in [[sum(u)/len(u) for u in zip(*r)],list(map(max,zip(*r)))]: print(*[round(v,5) for v in x])
