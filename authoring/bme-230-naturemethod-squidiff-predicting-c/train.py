import torch as th
import numpy as np
from network import MLPModel
from diffusion import GaussianDiffusion,ModelMeanType,ModelVarType
th.manual_seed(391)
th.set_num_threads(2)
th.use_deterministic_algorithms(True)
m=MLPModel(24,24,2,hidden_sizes=96,time_pos_dim=96,time_embed_dim=96,use_encoder=True)
d=GaussianDiffusion(betas=np.linspace(.001,.01,500),model_mean_type=ModelMeanType.EPSILON,model_var_type=ModelVarType.FIXED_LARGE,loss_type=None)
opt=th.optim.Adam(m.parameters(),lr=.001)
r=np.random.default_rng(4907)
# Six co-expression modules across three terminal branches.
N=24000
s=r.random((N,1))
b=r.integers(3,size=N)
base=r.uniform(-.4,1.2,24)
modules=np.column_stack((1-s,s,4*s*(1-s),s*np.eye(3)[b]))
lograte=base+2.1*modules.repeat(4,1)+r.normal(0,.2,(N,6)).repeat(4,1)
count=r.poisson(r.gamma(9,np.exp(lograte)/9)*r.lognormal(0,.3,(N,1)))
x=th.tensor(np.log1p(count*240/(count.sum(1,keepdims=True)+1)),dtype=th.float32)
np.savez('/out/bank.npz',x=x.numpy(),s=s.ravel(),b=b)
for k in range(4600):
    if k==3600:opt.param_groups[0]['lr']=.0002
    v=x[th.randint(N,(192,))]
    t=th.randint(500,(192,))
    eps=th.randn_like(v)
    pred=m(d.q_sample(v,t,eps),t,x_start=v,drug_dose=None,control_feature=None)
    loss=(eps-pred).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if k%500==0:print(k,loss.item(),flush=True)
np.savez('/out/frozen.npz',**{k:v.numpy() for k,v in m.state_dict().items()})
