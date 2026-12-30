import json,sys
P=[.0645,.0575,.172,.0975,.208]
W=[.0818,.0785,.182,.104,.218]
for f in sys.argv[1:]:
 r=json.load(open(f+'.json'))
 print(f,r['elapsed_sec'],r['counts'])
 s=r['summary']
 for k,p,w in zip(s['pooled'],P,W):
    x=s['pooled'][k]
    y,n=max((a[k],key[:3]) for key,a in s['regimes'].items())
    print(f'{k} {x:.6f} {100-100*x/p:.2f} {n} {y:.6f} {100-100*y/w:.2f}')
 print('R04',s['regimes']['R04_heavy_block_faults'])
