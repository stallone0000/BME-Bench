import json,sys
for l in sys.argv[1:]:
 d=json.load(open('results/'+l+'.json'))
 print(l)
 for c in d['cases']:
    if c['name']!='regime_ceiling': continue
    e=c['detail']['errors']
    v=[x/y for x,y in zip(e,[.142,.0915,.135,.113,.0915])]
    print(c['family'][:2],*[round(sum(x**k for x in v)**(1/k)/.8,4) for k in (4,6,8)], 'route*1.25',round((sum((x/(1.25 if i==2 else 1))**8 for i,x in enumerate(v)))**.125/.8,4))
