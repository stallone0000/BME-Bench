import time,torch,signals,adapter
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
a=adapter.Adapter()
x=torch.tensor(signals.suite(17685),device='cuda')
start=time.time()
q=a.pack(x)
torch.cuda.synchronize()
print('time',time.time()-start,'mem',torch.cuda.max_memory_reserved()/2**20,open('/sys/fs/cgroup/memory.peak').read())
import numpy as np
from scipy.fft import dct,idct
u=x.cpu().numpy().astype(float)
v=idct(q.cpu().numpy()/128, norm="ortho")
floor=np.linalg.norm(np.sort(abs(dct(u,norm='ortho')))[:,:-164],axis=1)
err=v-u
me=(a.model.receive(x)-a.model.receive(torch.tensor(v,dtype=x.dtype,device=x.device))).cpu().numpy()
scores=np.column_stack((np.sqrt((np.linalg.norm(err,axis=1)/floor)**2-1),np.linalg.norm(np.fft.rfft(err,norm="ortho")[:,48:182],axis=1)*np.sqrt(2)/floor,np.sqrt(np.mean(me**2,axis=(2,3)))*1000))
print(np.sqrt((scores**2).mean(0)),np.sqrt((scores.reshape(12,16,4)**2).mean(1)))
