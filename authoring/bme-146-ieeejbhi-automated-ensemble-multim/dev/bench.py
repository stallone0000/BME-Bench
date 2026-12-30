import sys,time
sys.path[:0]=['/solution']
import numpy as np
import design
design.np=np
Xs = np.load('/runs/X.npy')
for spec in sys.argv[1:]:
    k,reps,steps,breadth,num=map(int,spec.split(','))
    t=time.monotonic()
    out=[]
    for i,X in enumerate(Xs[:num]):
        w=design.search(X,k,np.random.default_rng(999),reps,steps,breadth)
        out.append([np.linalg.norm(v) for v in np.split(w@X,[6,11,17])])
    rms=lambda x:np.sqrt(np.mean(np.square(x),axis=0))
    print(spec,round(time.monotonic()-t,3),rms(out).round(7),np.max(rms(np.reshape(out,(-1,6,4)).transpose(1,0,2)),0).round(6),np.max(out,axis=0).round(6),flush=True)
