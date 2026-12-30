import sys,json
for name in sys.argv[1:]:
 rows=[c for c in json.load(open('results/r2/'+name+'/results.json'))['cases'] if 'value' in c]
 if not rows: continue
 print(name)
 for r in rows[:7]:
    print(r['name'],f"{r['value']:.6g}",f"{max(c['value'] for c in rows if c['name']==r['name']):.6g}")
