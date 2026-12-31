from compare import *
for n in sys.argv[1:]:
 p=Path(__file__).parent/n/'results.json'
 if not p.exists(): continue
 r=json.loads(p.read_text())
 print(n,r['counts'],r['wall_sec'])
 rows=[c for c in r['cases'] if 'value' in c]
 if rows:
    hr={c['name'][4:]:100*(1-c['value']/c['limit']) for c in rows}
    print(min(hr.values()),max(hr.values()),{k:round(v,2) for k,v in hr.items() if not 15<=v<=24})
 print([c['detail'] for c in r['cases'] if 'detail' in c and not c['pass']][:3])
