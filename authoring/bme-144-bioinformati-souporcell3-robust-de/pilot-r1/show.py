import sys,json,pathlib
for name in sys.argv[1:]:
    p=pathlib.Path(__file__).parent/'r1-results'/name/'results.json'
    if not p.exists():continue
    r=json.loads(p.read_text())
    print(name,r["counts"],r["summary"])
    for x in r['cases']:
        m=x.get('metrics',{})
        if 'lanes' in m:
            print('%-12s'%x['name'],*[round(m[k],5) for k in ['min_donor_recall','ari',*r['summary']['pooled'],'cluster_sec','consensus_sec']], [round(i['singlet_loss'],3) for i in m['lanes']])
        elif not x['pass'] and not x['name'].startswith('pooled'):print(x['detail'])
