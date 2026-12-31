from phantom import record
from score import errors
import bank,torch,time,numpy as np
torch.set_num_threads(1)
torch.manual_seed(0)
net=bank.load()
for seed in (8193,22033):
    values=[]
    start=time.time()
    for i in range(12):
        p,g,d=record(seed,i)
        w,m=net.model.separate(p)
        x=net.align(p,w,m)
        y=bank.render(net,x,p['noise'])
        values.append(errors(g,y,d,m))
        print(seed,i,values[-1],time.time()-start,flush=True)
    print('avg',np.mean(values,0),'max',np.max(values,0),flush=True)
