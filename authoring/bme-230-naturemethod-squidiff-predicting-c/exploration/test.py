from cases import *
import time,resource,torch,sys
from engine import load,run
model,clock=load()
with torch.no_grad():
    for i in range(int(sys.argv[1])):
        t=time.time()
        b,r=make(82197,i)
        b['y']=b['panel'][None,:,:]
        z=model.encoder.trajectory_codes(*[torch.from_numpy(b[k]).flatten(0,1) for k in ('start','finish')],11)
        p=clock.atlas(model,torch.from_numpy(b['start']).flatten(0,1),z).numpy().reshape(-1,3,11,24).astype(float)
        print(p.min(), p.max(),np.mean((p[:,:,0]-p[:,:,-1])**2),time.time()-t,flush=True)
        truth=sample(b,r,p)
        c,h=clock.resolve(p,b)
        print(i,losses(p,c,h,truth),time.time()-t,resource.getrusage(0).ru_maxrss,flush=True)
