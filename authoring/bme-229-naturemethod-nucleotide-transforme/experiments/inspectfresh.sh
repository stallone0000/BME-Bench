docker exec -i -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 "$1" python3 -B - <<'PY'
import glob,sys
sys.path.append('/tests')
import torch,numpy as np
from evaluate import score
from fixtures import generate
torch.set_num_threads(1)
d = open(glob.glob('/tmp/tmp*/cache')[0],'rb').read()
v=[]
for k in range(len(d)//1680):
    a=bytearray(d[1680*k:1680*(k+1)])
    v.append(score(generate(67392041,k//5,k%5),torch.frombuffer(a,dtype=torch.long,count=30),torch.frombuffer(a,dtype=torch.float64,offset=240).reshape(2,3,30)))
np.set_printoptions(linewidth=140,precision=4)
print(len(v),np.mean(v,0),np.max(v,0))
print(np.array(v[:len(v)//5*5]).reshape(-1,5,6).mean(1).max(0))
print(np.array(v)[:8])
PY
