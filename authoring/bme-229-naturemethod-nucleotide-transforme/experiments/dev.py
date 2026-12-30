from fixtures import generate
from evaluate import score
from layers import *
import sys,time,numpy as np
torch.set_num_threads(1)
np.set_printoptions(linewidth=200)
from threadpoolctl import threadpool_limits
import scipy.optimize
threadpool_limits(1)
exec(open('/devwork/core.py').read()+open('/devwork/'+sys.argv[1]+'.py').read())
start=time.monotonic()
for i in range(int(sys.argv[2])):
    p=generate(int(sys.argv[3]) if len(sys.argv)>3 else 19887,i%12,i//12)
    print(i,score(p,*compile_cache(p)),round(time.monotonic()-start,2),flush=True)
