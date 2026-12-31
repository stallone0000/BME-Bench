import numpy as np, main, sys, time
from phantom import make
from score import score
start=time.time()
for coef in map(float,sys.argv[2:]):
    from transforms import fem
    exec(open('transforms/fem.py').read().replace('3.0*Dk',f'{coef}*Dk'),fem.__dict__)
    out=[]
    for row in range(12):
        group=[]
        for rep in range(int(sys.argv[1])):
            d,v=make(row,rep,821042)
            group.append(score(d,v,main.estimate(d))[0])
        out.append(np.mean(group,0))
    print(coef,np.mean(out,0),time.time()-start,flush=True)
