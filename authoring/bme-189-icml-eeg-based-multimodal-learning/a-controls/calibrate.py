import sys,time,torch
from phantom import *
from metrics import measure
from nets.HMultimodalNet import HMultimodalNet
torch.set_grad_enabled(False)
start=time.time()
all_rows=[]
for r in range(12):
    c,z=simulate(int(sys.argv[1]),r)
    model=HMultimodalNet(c['curvature'])
    bank=[x.numpy() for x in model(c['waves'])]
    pair=model.recover(c,bank)
    import engine
    post=engine.recover(c)
    row=measure(c,z,pair,bank,post)
    all_rows.append(row)
    print(r,*row,round(time.time()-start,2),flush=True)
    del pair,c,post
print('mean',*np.mean(all_rows,0))
