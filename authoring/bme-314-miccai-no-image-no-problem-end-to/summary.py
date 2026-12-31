import json,sys
for file in sys.argv[1:]:
    x=json.load(open(file))
    print(file,x.get('resources'),x.get('abort_reason'))
    if not x.get('pooled_metrics'):
        print([c for c in x['cases'] if not c['passed']][:1])
        continue
    rows=x['regime_metrics']
    for k,r in [*rows.items(),('pooled', x['pooled_metrics']),('worst',{k:max(row[k] for row in rows.values()) for k in x['pooled_metrics']})]:
        print(f'{k[:7]:7}',*(f'{val:.6f}' for val in r.values()))
    print([c['id'] for c in x['cases'] if not c['passed']])
