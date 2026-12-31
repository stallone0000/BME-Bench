import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.extend(['/tests','/solution','/controls'])
from phantom import *
import strong_competent_baseline as bl,inverse,time
for i in [0,4,9]:
    a,u=cohort(12,i,32)
    for alg in (inverse,bl):
        t=time.time()
        p=alg.estimate(a)
        print(alg.__name__,i,round(time.time()-t,2),np.sqrt(np.mean((p-u)**2)),np.std(p-u,axis=1).mean(),np.percentile(np.max(abs(p-u),axis=(1,2)),[10,50,90]),flush=True)
