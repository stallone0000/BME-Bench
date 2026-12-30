import json,sys
for name in sys.argv[1:]:
 d=json.load(open(f'results/r2/{name}/results.json'))
 print(name,d['counts'])
 for r in d['cases']:
    if 'value' in r:
        if r['name']=='Field': print('\n',r['family'].ljust(10),end=' ')
        print(f"{r['value']:.5g}",end=' ')
    elif not r['pass']: print(r)
 print()
