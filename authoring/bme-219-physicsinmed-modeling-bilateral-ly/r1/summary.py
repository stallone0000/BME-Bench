import json,sys,pathlib
for arg in sys.argv[1:]:
 p=pathlib.Path(arg)
 r=json.loads((p/'results.json').read_text())
 print(p.name,(p/'reward.txt').read_text().strip(),r['counts'],r.get('output_sha256'))
 for name,v in r['families'].items():
    print('%25s'%name,v['fail'], ' '.join('%.7f'%x for x in v.get('means',v.get('pooled',{})).values()), v.get('metrics',''))
 print([c.get('detail') for c in r['cases'] if c['status']=='fail'][:3])
