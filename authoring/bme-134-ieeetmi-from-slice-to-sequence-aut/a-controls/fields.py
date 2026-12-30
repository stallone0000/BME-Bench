import sys
sys.path.insert(0,'/tests')
from phantom import generate
for seed in (831509,4817193,105972111):
    margin=float('inf')
    maxrows = 0
    for r in range(12):
        for i in range(8):
            (v,d,m),t=generate(seed,r,i)
            margin=min(margin,t[:,2:4].min(),(v.shape[:0:-1]-t[:,4:]).min())
            maxrows=max(maxrows,max((d[:,0]==z).sum() for z in range(18)))
    print(seed,margin,maxrows)
    assert margin>0 and maxrows<=40
