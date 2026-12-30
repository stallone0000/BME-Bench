import torch
from field import Field, calibrate, make_block, phantom
from haar import dwt_3d, idwt_3d
from score import rms
from standalone import synthesize
from strong_competent_baseline import integrate_ode
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.manual_seed(2718)
net, block = calibrate(), make_block()
case = phantom(3, 98741+3*173)
f = Field(net,block,case)
z,atlas,mu,sigma,_,_=case
t=.97
x=t*mu+((1-t)**2+(t*sigma)**2).sqrt()*z
v,s = f(t,x)
base = lambda mod,args,y: (torch.zeros_like(y[0]),torch.zeros_like(y[1]))
hook = net.register_forward_hook(base)
print("velocity RMS change with uncertainty removed",rms(v-f(t,x)[0]))
hook.remove()
for layer in (block.out_proj_spatial,block.out_proj_depth):
    hook = layer.register_forward_hook(lambda mod,args,y: torch.zeros_like(y))
    print("velocity RMS change without projection",rms(v-f(t,x)[0]))
    hook.remove()
print("single-level max reconstruction defect", (idwt_3d(*dwt_3d(atlas))-atlas).abs().max().item())
print("band energy defect",abs(float(mu.square().sum()-atlas.square().sum())))
def evaluate(t,x):
    v,s=f(t,x)
    log=s[:,:,None,None,None]
    return v,s,.5*((v-mu).square()*(-log).exp()+log)
mid,final,risk=integrate_ode(evaluate,z,mu,sigma,32)
image=idwt_3d(*final.split(1,1))
independent=synthesize(f,z,mu,sigma)
print("standalone discrepancy",[(x-y).abs().max().item() for x,y in zip(independent,(mid,image,risk))])
