from pipeline import *
import sys
sys.path.insert(0,'/tests')
from phantom import case
import util.dataset as d
fn = d.coupling
def probe(*args):
    val = fn(*args)
    print(np.round(np.quantile(args[2][:,np.any(args[2]!=0,0)],[0,.5,1],axis=0),2))
    history.append(val)
    return val
d.coupling = probe
for i in [10,4]:
    for j in ([1,10] if i==10 else [12]):
        history=[]
        phone, scope, truth, masks = case(np.random.default_rng([815390,i,j]), i,j)
        wave = Recording().recover(phone,scope)
        clean, bg = Recording().align(truth)
        rms=np.linalg.norm(wave-clean)/np.linalg.norm(clean)
        if rms>.052:
            print(i,j,rms,np.round(history,4),flush=True)
