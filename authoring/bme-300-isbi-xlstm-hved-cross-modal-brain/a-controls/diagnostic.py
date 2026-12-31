import sys
sys.path[:0]=['/tests','/workspace']
from grade import make, score, np
from engine import infer,torch,GaussianBank
for i in (1,0,2):
    for seed in (911763,37518062):
        errors=[]
        for j in range(24):
            ex,t,y=make(seed,i,j)
            x = {k: torch.from_numpy(v) if k!='psf' else float(v) for k,v in ex.items()}
            lab, pred = infer(**x)
            delta=GaussianBank.calibrate(**x)[0].numpy()
            bias=delta-(y-ex['atlas'])
            err,_=score(lab.numpy(),pred.numpy(),t,y,ex['present'])
            errors.append(err)
            if i==1:
                print(seed,j,'bias',round(1000*bias[i,t!=0].mean(),2),'delta',np.round(ex['signature'][1:4,i],3),'tc',round(err[1],3),flush=True)
        print(i,seed,np.mean(errors,axis=0),flush=True)
