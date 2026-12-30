import bench as b,sys,time,numpy as np,fit
if sys.argv[1]=="rms":
 import runpy
 fit.transfer=runpy.run_path("/controls/strong_competent_baseline/fit.py")["transfer"]
b.bind('/aux/ref.so')
if len(sys.argv)>2:b.SEED=int(sys.argv[2])
np.set_printoptions(precision=5,suppress=True)
if len(sys.argv)>3:
 d=fit.__dict__
 exec(open("/workspace/fit.py").read().replace(".44,.37,.35,.88,1.,1.02",sys.argv[3]),d)
acc=[]
for i in range(8):
 case,truth=b.specimen(i)
 target=b.cycle(case,truth,stride=2)
 base=b.errors(b.cycle(case,truth),target)
 t=time.time()
 if sys.argv[1] in ('exact','rms'):
    x=truth
 else:
    m,prior=fit.unloaded(case,True)
    split=time.time()
    x=fit.conditioning(case,m,prior)
    print(i,'infer',round(split-t,2),round(time.time()-split,2),(x-truth)*1e6)
 out=fit.transfer(case,x)
 score=b.errors(b.cycle(case,out),target)/base
 acc.append(score)
 print(i,'score',round(time.time()-t,2),score,flush=True)
print('mean',np.mean(acc,axis=0),'max',np.max(acc,axis=0))
