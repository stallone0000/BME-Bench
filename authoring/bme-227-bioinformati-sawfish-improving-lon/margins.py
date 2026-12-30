from test_metrics import *
for name in sys.argv[1:]:
    p=pathlib.Path(name+'.log')
    if not p.stat().st_size: continue
    r=json.loads(p.read_text().splitlines()[0])
    worst=[]
    print(name,r['reward'],r['seconds'])
    for j,(row,b) in enumerate(zip([r['pooled']]+r['regimes'],[POOL]+LIMITS)):
        ms=[100*(1-x/y) for x,y in zip(row,b)]
        if j==0 or min(ms)<15 or max(ms)>24: print(j,*[round(x,3) for x in ms])
        if j:worst.extend(ms)
    print('range',min(worst),max(worst))
