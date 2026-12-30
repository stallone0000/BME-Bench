import sys,json,pathlib,ast
def results(name):
    base=pathlib.Path(__file__).parent/'r1-results'/name
    if not (base/'results.json').exists():return
    r=json.loads((base/'results.json').read_text())
    code=(base/'tests/verify.py').read_text()
    constants={}
    exec(code[code.index('AXES ='):code.index('TOTAL_TIME_LIMIT_SEC')],constants)
    caps={**constants['REGIME_CAPS'],'pooled':list(constants['POOLED_CAPS'].values())}
    print(name,(base/'reward.txt').read_text().strip(),r['counts'],r['summary']['total_elapsed_sec'],r['summary']['peak_combined_mib'])
    print(list(constants['AXES']))
    for family,values in [*r['summary']['regimes'].items(),('pooled',r['summary']['pooled'])]:
        v=list(values.values())
        print('%-14s'%family,' '.join('%7.5f'%x for x in v), '   ', ' '.join('%5.1f'%(100*(1-x/y)) for x,y in zip(v,caps[family])))
    for x in r['cases']:
        if not x['pass'] and x['name']!='regime_caps' and 'pooled' not in x['name']:
            print(x['name'],x['detail'])
for n in sys.argv[1:]:results(n)
