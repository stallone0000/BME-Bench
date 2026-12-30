import io,sys
from pathlib import Path
source=Path(sys.argv[1]).read_text().replace('hap = []','hap = []; cuts = {}').replace('hap.extend','cuts.update({x+tract+y:len(x)+8 for x,y in edges});hap.extend').replace('print(len(sizes)', 'record(regime,panel,hap,sizes,cuts if panel<4 else {});print(len(sizes)')
rows=[]
def record(regime,panel,hap,sizes,cuts):
    left,right=set(),set()
    skew=0
    for s in hap:
        k=cuts.get(s,len(s)//2)
        left.add(s[:k]);right.add(s[k:])
        skew+=abs(2*k-len(s))
    idle=0
    for side in (left,right):
        lens=sorted(map(len,side),reverse=True)
        idle+=sum(lens[i-i%4]-v for i,v in enumerate(lens))
    t=sum(sizes)
    rows.append((t*sum(map(len,hap)),t*sum(map(len,left)),t*sum(map(len,right)),
                 len(sizes)*(len(left)+len(right)),2*len(sizes)*len(hap),skew*t,idle*t))
def ratios(group):
    n,f,g,u,v,s,w=map(sum,zip(*group))
    return (f/n,g/n,u/v,s/n,w/(f+g))
exec(source)
generate(io.StringIO())
for j,name in enumerate(NAMES):
    print(name,*ratios(rows[j*5:j*5+5]))
print('pooled',*ratios(rows))
