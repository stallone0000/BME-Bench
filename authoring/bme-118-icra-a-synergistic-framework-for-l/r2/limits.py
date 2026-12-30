from pathlib import Path
import sys
from show import fields,read
from math import sqrt
lengths=[54,62,58,66,72,64,54,62,62,66,72,64,64,54]
def simulate(seed,extra):
    x=read(seed)[:-1]
    for idx,n in extra.items():x[idx]=read(n)[idx]
    m=[max(z) for z in zip(*(r for _,r in x))]
    m[8]=min(r[8] for _,r in x)
    rms=[sqrt(sum(l*r[j]**2 for l,(_,r) in zip(lengths,x))/sum(lengths)) for j in range(6)]
    print(seed,'worst',*[round(y,5) for y in m])
    print(seed,'pool',*[round(y,5) for y in rms])
    return x
if __name__=='__main__':
 for seed in ['dev9','s9','s10']: simulate(seed,{9:'s10'})
 for seed in ['sb9','sb10','sb11']:
    rows=simulate(seed,{9:'sb10'})
    print([ (n,round(v[0],4),round(v[3],5)) for n,v in rows if v[0]>.118 or v[3]>.043])
