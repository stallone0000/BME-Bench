import json,sys,pathlib
for arg in sys.argv[1:]:
    r=json.loads((pathlib.Path(__file__).parent/arg/'results.json').read_text())
    print(arg,r['counts'],r['runtime_sec'])
    if not r['aggregates']:print([x['detail'] for x in r['cases'] if not x['passed']][:2])
    for row in r['regimes']+[dict(name="pooled",metrics=r['aggregates'])]:
        print(row['name'],*[round(row['metrics'][k],5) for k in ('spatial','identity','family','phantom','lost_rep')] if row.get('metrics') else row.get('error',''))
