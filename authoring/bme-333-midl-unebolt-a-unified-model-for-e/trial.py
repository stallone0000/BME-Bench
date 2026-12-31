import sys, time, resource
sys.path[:0]=['/workspace','/tests']
from pipeline import *
from phantom import *
from metrics import errors
torch.set_num_threads(2)
start=time.time()
dec=Decoder()
results=[]
for i,key in enumerate(REGIMES):
    sims=[]
    for j in range(int(sys.argv[1])):
        rng=np.random.default_rng([int(sys.argv[2]),i,j])
        args=subject(rng,key,dec)
        pred=run(*(torch.from_numpy(a) for a in args[:-1])).numpy()
        sims.append(errors(pred,args[-1]))
    results.append(np.mean(sims,0))
    print(key,results[-1].round(5),round(time.time()-start,2),flush=True)
print('mean', np.mean(results,0),'max',np.max(results,0),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
