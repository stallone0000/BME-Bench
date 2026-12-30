import sys,json
for name in sys.argv[1:]:
    rows = json.load(open(name+'/results.json'))['cases']
    for r in rows:
        if r.get('name') in ('mean','worst','execution') or r['errors']:
            print(name,r['name'],r.get('family'),r['errors'],*[round(x,4) for x in r.get('metrics',{}).values()],r.get('regret',''))
    print('regret',max(r.get('regret',-1) for r in rows))
