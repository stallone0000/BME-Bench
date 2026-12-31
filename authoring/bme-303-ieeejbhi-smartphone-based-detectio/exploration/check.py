from pipeline import *
import sys
sys.path.insert(0,'/tests')
from phantom import case
a=[]
for i in [0,2,4,6,10,11]:
    for j in range(8):
        phone, scope, truth, masks = case(np.random.default_rng([815390,i,j]), i,j)
        clean, background = Recording().align(truth)
        source = features(scope)
        wave = Recording().recover(phone,scope)
        recovered = features(wave)
        clean_spec = features(clean)
        target = features(background)
        a.append(np.stack([target,source,recovered,clean_spec])[:,:,:45])
a=np.array(a)
for X in [a.mean(2),a.std(2)]:
    print('cols freq,truth,sd, (bias and sd) for scope,estimate,clean')
    for i in range(2,45,2):
        D=X[:,:,i]-X[:,0:1,i]
        print(i,*np.round([X[:,0,i].mean(),X[:,0,i].std(),*D.mean(0)[1:], *D.std(0)[1:]],3))
