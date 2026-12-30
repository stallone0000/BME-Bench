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
    if i==4:
        for a,u in sp:
            if min(abs(gt[gt[:,1]==u,0]-a))>6:
                w=v[a-16:a+16]; j=abs(gt[:,0]-a).argmin(); print(a,u,gt[j,0]-a,gt[j,1],np.round([w.min(),w.max(),abs(w.mean(axis=1)).max(),np.sort(np.ptp(w,0))[-2]]))
    r=measure(est,ref,sp,gt)
    print(i,round(time.time()-start,2),np.round(errors(r),5),r[2:].astype(int),flush=True)
    total.append(r)
print(errors(sum(total)),sum(total))
