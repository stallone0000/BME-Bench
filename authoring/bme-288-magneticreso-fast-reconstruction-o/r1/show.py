import json,sys
for path in sys.argv[1:]:
 r=json.load(open(path));print(path,r.get('counts'),r.get('resource'),r.get('fatal_error',''))
 for name,v in r.get('regimes',{}).items():
    print(name,*[round(v.get(a,0),6) for a in "field multicoil image detail noise_gain".split()])
 print('pool',*[round(v['value'],6) for v in r.get('pooled',{}).values()])
 print([c for c in r['cases'] if not c['pass']][:1])
