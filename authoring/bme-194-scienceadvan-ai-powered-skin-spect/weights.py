from pathlib import Path
from statistics import mean
d={}
for row in Path('logs/profile').read_text().splitlines():
    seed,j,k,*values=row.split()
    d.setdefault(seed,{}).setdefault(int(j),[]).append(list(map(float,values)))
for seed,rs in d.items():
    print(seed)
    for ratio in (1,2,4):
        w=[ratio**i for i in [3,2,1,0]]
        s=[mean(sum(a*b for a,b in zip(v,w))/sum(w)+.02*v[4] for v in vs) for vs in rs.values()]
        print(ratio,len(s),round(mean(s),7),round(max(s),7),[round(x,5) for x in s])
