from phantom import *
from metrics import *
from utils import *
import sys,time
folder=sys.argv[1] if len(sys.argv)>1 else '/sol'
for module,file in [('dataset','calibration'),('model','readout')]:
    exec(open(module+'.py').read().split('    # EDIT BELOW')[0]+open(folder+'/'+file).read())
m=source_model()
total=[]
for i in range(12):
    start=time.time()
    ex,no,g,v,ref,gt=make(i)
    c,b,f=acquire(m,torch.from_numpy(v))
    est=Calibration(ex,no,g).estimate()
    logits=Target(len(est))(est,no,g,len(v),c,b,f)
    sp=decode(len(v),c,logits)
    r=measure(est,ref,sp,gt)
    print(i,round(time.time()-start,2),np.round(errors(r),5),r[2:].astype(int),flush=True)
    total.append(r)
print(errors(sum(total)),sum(total))
