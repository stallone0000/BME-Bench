import sys,time,torch,numpy as np
sys.path[:0]=['/workspace','/tests']
from networks import Registration
from phantom import draw
from evaluate import measure
torch.manual_seed(0)
m=Registration((32,)*3).eval()
start=time.monotonic()
for seed in map(int,sys.argv[1:]):
    results=[]
    for k in range(12):
        data,truth=draw(seed,k)
        x=torch.from_numpy(data)[None]
        f,b=m(x)
        v,w=m.refine(x,f,b)
        with torch.no_grad():
            for a in (v,w):
                f,b=m.advance(f,b,a)
        r,s=measure(data,truth,f[0].numpy().astype(float),b[0].numpy().astype(float))
        results.append(np.r_[r,s])
        print(k,np.round(results[-1],5),flush=True)
    print('mean',np.mean(results,axis=0),'max',np.max(results,axis=0),'sec',time.monotonic()-start,flush=True)
