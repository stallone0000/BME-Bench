import sys,json
for name in sys.argv[1:]:
    d=json.load(open('results/'+name+'.json'))
    print(name,d['counts'],d.get('reward'))
    rows=[r for r in d['cases'] if 'ceiling' in r.get('metrics',{})]
    for i in range(0,len(rows),6):
        print(rows[i]['family'],*[f"{r['metrics']['headroom_pct']:.3f}" for r in rows[i:i+6]])
