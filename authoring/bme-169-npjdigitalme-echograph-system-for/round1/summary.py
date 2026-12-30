import sys,json
for arg in sys.argv[1:]:
 d=json.load(open('results/'+arg+'.json'))
 print(arg,d['reward'],d.get('elapsed_sec'),d['counts'])
 for c in d['cases']:
    if c['family']=='gates':
        print(c['id'],*(f"{v['value']:.7f}({v['headroom']:.1f})" for v in c['details'].values()))
    elif not c['pass']:
        print(c)
