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
for i,seed in [(4,97821461),(11,815390)]:
    for j in ([13] if i==4 else [15]):
        history=[]
        phone, scope, truth, masks = case(np.random.default_rng([seed,i,j]), i,j)
        wave = Recording().recover(phone,scope)
        clean, bg = Recording().align(truth)
        rms=np.linalg.norm(wave-clean)/np.linalg.norm(clean)
        if True:
            print(i,j,rms,np.round(history,4),flush=True)
