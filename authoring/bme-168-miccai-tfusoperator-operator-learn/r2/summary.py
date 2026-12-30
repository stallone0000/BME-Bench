import json,sys
for arg in sys.argv[1:]:
    try:
        a=json.load(open(arg+'.json'))
    except Exception: continue
    s=a.get('summary',{})
    print(arg,a['counts'],{k:v for k,v in s.items() if not isinstance(v,dict)})
    for k,v in s.get('regime_means',{}).items(): print(k,' '.join('%8.6f'%n for n in v))
    for x in a['cases']:
        if 'value' not in x and not x['passed']: print(x['id'],x['detail'])
