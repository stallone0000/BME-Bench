import time, sys
from recorder import *
from phantom import sample
from metrics import scores
torch.set_num_threads(1)
m=calibrated()
for i in range(int(sys.argv[1])):
    args,y,z=sample(i,int(sys.argv[2]),m)
    t=time.time()
    x,w=m.recover(*args)
    print(i, time.time()-t, scores(x,w,y,z,args[1]),'sd',z.std().item(),(w-z).std().item(),x.abs().max().item(),x.mean(1).abs().max().item(),flush=True)
