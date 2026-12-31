import sys,inspect
sys.path[:0]=['/tests','/workspace']
import method
from suite import *
source=inspect.getsource(samples).replace('rng = np.random','if j!=8: continue\n        rng = np.random')
exec(source)
for i,(_,data,truth,change,active) in enumerate(samples(8837904,24)):
    b,z = method.fit(*[data[x] for x in ['prior','maps','mask','kspace','boxes']])
    loss=np.linalg.norm(z.numpy().sum(0)-change)/np.linalg.norm(change)
    if loss>.2:
        print(i,loss)
        for p,(l,t,r,bot) in zip(z,data['boxes']):
            a=p.numpy()[t:bot,l:r]
            c=change[t:bot,l:r]
            print([(round(float(np.linalg.norm(x)),3),np.unravel_index(abs(x).argmax(),c.shape)) for x in (a,c)])
