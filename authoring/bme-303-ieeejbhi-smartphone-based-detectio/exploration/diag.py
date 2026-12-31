from pipeline import *
import sys
sys.path.insert(0,'/tests')
from phantom import case
import util.dataset as d
fn = d.coupling
def probe(*args):
    val = fn(*args)
    history.append(val)
    return val
d.coupling = probe
for i in [10,4,11,9,7,1,3,2]:
    for j in range(16):
        history=[]
        phone, scope, truth, masks = case(np.random.default_rng([815390,i,j]), i,j)
        wave = Recording().recover(phone,scope)
        clean, bg = Recording().align(truth)
        rms=np.linalg.norm(wave-clean)/np.linalg.norm(clean)
        if rms>.052:
            print(i,j,rms,np.round(history,4),flush=True)
