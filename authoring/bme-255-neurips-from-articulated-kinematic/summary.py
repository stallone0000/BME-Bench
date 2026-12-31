import json,sys,pathlib
for label in sys.argv[1:]:
    d = json.loads((pathlib.Path("r2-results")/label/'results.json').read_text())
    print(label,d['reward'],d['counts'],d['runtime'])
    for c in d['cases']:
        if not c['passed'] and 'ceiling' not in c:
            print(c['name'],c['detail'][:180])
    for k,x in d['metrics'].items():
        print(k, *[round(v,7) for v in x.values()])
