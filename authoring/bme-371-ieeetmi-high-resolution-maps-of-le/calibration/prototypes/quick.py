import sys,time,numpy as np
from phantom import generate
from score import score
import mechanics
from importlib.util import spec_from_file_location,module_from_spec
def model(path):
    spec = spec_from_file_location("algo",path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
mechanics.solver=model(sys.argv[1])
t=time.time()
scores=[]
for reg in range(12):
    a=[]
    for rep in range(int(sys.argv[2])):
        c,target=generate(int(sys.argv[3]),reg,rep)
        a.append(score(c,target,mechanics.compute_strains(c)))
    scores.append(np.mean(a,axis=0))
    print(reg,scores[-1],flush=True)
print('pool',np.mean(scores,axis=0),'max',np.max(scores,axis=0),time.time()-t)
