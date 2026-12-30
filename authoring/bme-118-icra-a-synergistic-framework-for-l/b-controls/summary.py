import sys,json
for p in sys.argv[1:]:
 d=json.load(open(p))
 print(p,d['counts'])
 for x in d['cases']:
    if not x['pass'] or x.get('family')=='pooled': print(x['name'],x.get('value'))
 for metric in ['backbone','tracking','speed','acceleration','exposure','gap','peak']:
    vals=[x['value'] for x in d['cases'] if x['name'].endswith('/'+metric)]
    if vals: print(metric, (min if metric=='gap' else max)(vals))
