"""Numerical dependence check on the first protocol. No changes to scoring."""
from phantoms import batch
from runner import MedicalRunner, modulation
import torch
import numpy as np

torch.set_num_threads(2)
args, truth = batch(326,0,8)
x1,pet,body,table,step,xt,sigma,region,organs = args
runner = MedicalRunner()
d = runner.diffusion
scale = modulation(pet,region,organs)
print('scale min/max',scale.min().item(),scale.max().item())
for name,other in [('region',modulation(pet,6-region,organs)),('organ',modulation(pet,region,organs*torch.tensor([0.,1.,1.,1.]))),('pet',modulation(torch.zeros_like(pet),region,organs))]:
    diff = (scale-other).abs()[body].mean().item()
    print('scale MAE varying',name,diff)
    assert diff>0
torch.manual_seed(800)
a = d.q_sample(step,truth[1],x1,noise_scale=scale)
torch.manual_seed(800)
b = d.q_sample(step,truth[1],x1)
print('state MAE versus uniform',(a-b).abs()[body].mean().item())
inputs = (x1,pet,body,scale,table,step,xt,sigma)
clean = d.correct_source(*inputs)
def recover(clean,p,s):
    net = runner.predict(clean,x1,p,body,s,table,step,xt,sigma)
    return runner.compute_pred_x0(step,xt,net)
y = recover(clean,pet,scale)
for name,y2 in [('raw source', recover(x1,pet,scale)),('no PET',recover(clean,torch.zeros_like(pet),scale)),('flat scale',recover(clean,pet,torch.ones_like(scale)))]:
    print('endpoint MAE change', name, (y2-y).abs()[body].mean().item(),(y2-y).abs()[truth[2]].mean().item())
from phantoms import slice_data,REGIMES
for j,spec in enumerate(REGIMES):
    rng = np.random.default_rng([326,j])
    organs=np.stack([slice_data(rng,spec)[7] for _ in range(48)])
    print(j,'prior presence',organs.sum(0))
