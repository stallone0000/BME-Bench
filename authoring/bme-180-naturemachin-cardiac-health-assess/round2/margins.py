from summary import data
import sys
for f in sys.argv[1:]:
    r=data(f)
    m=sorted((e['headroom_pct'],n,k) for n,x in r['metrics'].items() for k,e in x.items())
    print(f,r['counts'],r['resources'])
    if m:print(m[0],m[-1],[(round(v,3),n,k) for v,n,k in m if not 15<=v<=24])
