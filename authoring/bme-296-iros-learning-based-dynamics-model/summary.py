import sys,json
for path in sys.argv[1:]:
    lines = open(path).readlines()
    if not lines: continue
    r=json.loads(lines[0])
    print(path, 'time',round(r['seconds'],1))
    for k,x in [('pooled',r['pooled']),('worst',map(max,zip(*r['cases']))),('peak',r['peak'])]:
        print(k,*[round(i,5) for i in x])
