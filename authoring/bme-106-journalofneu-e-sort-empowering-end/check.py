from utils import *
from phantom import *
m=source_model()
for i in range(12):
    ex,no,g,v,ref,gt=make(i)
    c,b,f=acquire(m,torch.from_numpy(v))
    d=np.min(abs(gt[:,0,None]-c[None,:]),axis=1)
    print(i,len(c),len(gt),np.mean(d>16),np.quantile(d,.95),np.linalg.norm(ex[:,:,19:79].mean(1)-ref)/np.linalg.norm(ref))
