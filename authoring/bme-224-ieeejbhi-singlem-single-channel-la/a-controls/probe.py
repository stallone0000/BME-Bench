"""Private calibration recovery and wire stress check, outside scored workloads."""
from pathlib import Path
import torch
import numpy as np
from scipy.fft import idct
from adapter import Adapter
import workload
torch.manual_seed(0)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
ns={'np':np}
exec('def recover(x):\n'+Path('/controls/front').read_text()+'        return fit',ns)
model=Adapter()
for seed in (2026123102, 392847437151942892):
    data=workload.generate_quality_dataset(seed)
    u=data['u_all']
    x=np.empty_like(u,dtype=np.float32)
    for label in ('q1','q2'):
        x[data[label+'_idx']]=data[label+'_x']
    z=ns['recover'](torch.from_numpy(x))
    print(seed,'maximum acquisition error uV', abs(z-u).max())
    assert abs(z-u).max()<5.e-6
# Stress full-scale sensor excursions and saturation on a burst
rng=np.random.default_rng(335534)
arr=rng.normal(size=(8,464))
for row in arr:
    row[:] = workload._condition(row,rng,15.)
    row *= 100/abs(row).max()
arr[-1]=100*np.sin(np.arange(464)*np.pi/2)
x=torch.tensor(arr,dtype=torch.float32,device='cuda')
q=model.pack(x).cpu().numpy()
y=idct(q.astype(float)/128,norm='ortho')
print('maximum slots',np.count_nonzero(q,axis=-1).max(),'peak uV',abs(y).max())
assert np.count_nonzero(q,axis=-1).max()<=164 and abs(y).max()<=100
