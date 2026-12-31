from summary import *
for name,seed in [('dev1','1452801'),('stress1','7310983')]:
    s=next((json.loads(line)[seed] for line in (d/'more.log').read_text().splitlines() if line.startswith('{"'+seed)),None)
    if not s:continue
    r=read(name)['regimes']
    comb=[[.6*x+.4*y for x,y in zip(a,b)] for a,b in zip(r,s)]
    rec=dict(pooled=[sum(x)/12 for x in zip(*comb)],worst=[max(x) for x in zip(*comb)])
    print(name,rec,margins(rec))
    if name=='dev1':
        rows=read('strongpilot')['regimes']
        print('limits',[[round(v/.794,5) for v in values] for values in rec.values()])
