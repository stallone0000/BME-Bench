from instrument import *
from phantom import sample
from score import metrics
import sys,time,resource
from importlib import import_module
torch.set_num_threads(1)
m=Instrument(800)
fn = import_module(sys.argv[1]).recover
for case in range(12):
    x,args=sample(m,case,int(sys.argv[2]))
    st=time.time()
    out=fn(m.patch_embed,*args)
    print(case, *metrics(m,x,np.isnan(args[0]),out), time.time()-st, float(abs(out-x).max()),flush=True)
