import json,sys,pathlib
keys = "part depth joint velocity acceleration".split()
def row(x):
    return ' '.join('%10.7f'%x[k] for k in keys)
for l in sys.argv[1:]:
    d = json.loads((pathlib.Path("r1-results")/l/'results.json').read_text())
    print(l,d['reward'],d['counts'],d.get('runtime'))
    for c in d['cases']:
        if c['family']=='contract_integrity' and not c['pass']:print(c)
    m=d['metrics']
    for r,x in m['regimes'].items(): print(r[:3],row(x))
    if m['pooled']:
        print("avg",row(m['pooled']))
        print("max",row({k:max(x[k] for x in m['regimes'].values()) for k in keys}))
    else:
        print(d['cases'][4])
