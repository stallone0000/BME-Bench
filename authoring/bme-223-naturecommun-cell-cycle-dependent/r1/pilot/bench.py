import sys,numpy as np,subprocess,time
from phantom import case
for panel in range(12):
    N=int(sys.argv[2])
    start=time.monotonic()
    batch=[case(int(sys.argv[3])+panel*100000+j,panel) for j in range(N)]
    payload=str(N)+'\n'+''.join(x[0] for x in batch)
    t=time.monotonic()
    out=subprocess.check_output([sys.argv[1]],input=payload.encode()).splitlines()
    it=iter(out)
    sums=np.zeros(5)
    for _,(groups,sizes,truth,mat,z) in batch:
        vals=[np.fromstring(next(it),sep=' ') for d in sizes]
        assert all(len(v)==d for v,d in zip(vals,sizes))
        pred=np.concatenate(vals)
        err=np.add.reduceat((pred-truth)**2,np.cumsum(sizes)-sizes)
        sums+=np.array([err[groups==i].mean() for i in range(4)]+[np.mean((pred[:len(mat)]@mat-z)**2)])
    print(panel,sums/N,round(t-start,3),round(time.monotonic()-t,3),flush=True)
