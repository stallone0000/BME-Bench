import math,sys
sys.path[:0]=['/tests','/workspace']
import torch
import hidden_grader as m
from sensor import rectify_scan

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8), (a,b)
s=(.16,.17,.4)
z,y,x=torch.meshgrid(*[torch.arange(n,device='cuda',dtype=torch.float64) for n in (13,17,21)],indexing='ij')
q=torch.stack((x,y,z),-1)
zero=q*0
for u,det in [(zero,1.),(q*.2,1.2**3),(torch.stack((y*.2,x*-.3,z*.1),-1),1.06*1.1),(q*q.new_tensor([-2.,0,0]),-1.)]:
    ok,lo,hi=m.check_discrete_volume_ratios(u)
    assert ok==(det>0)
    for val in [lo,hi]:
        close(val,det)
a=q.new_zeros(3,2,13,3,2)
b=a[0].clone()
labels=q.new_tensor([[1,0],[0,1]])
def score(u=zero,v=zero,t=zero):
    return m.compute_pair_metrics(u,v,[*a,labels*.5],t,b,labels,s)
u=zero+q.new_tensor([0,1.,-1.])
mag=math.hypot(s[1],s[2])
for actual,want in zip(score(u,-u).values(),[mag,mag,.125,0,0,0]):
    close(actual,want)
close(score(q*.1)['D'],math.sqrt(3)*.105)
close(score(u,zero,zero+x[...,None].square())['E'],mag/(2*math.sqrt(sum(p*p for p in s))))
a[2,0,:,0,0] = 1.
close(score()['B'],s[0])
close(score()['F'],s[0]/6)
a[2,0,:,1,1] = 1.3
a[2,0,:,2,0] = .7
delta=torch.stack((1+.7*(y/8-1),1.3*(x/10-1)),-1)*q.new_tensor(s[:2])
close(score()['F'],delta.square().sum(-1).mean().sqrt().item()/6)
a.zero_()
a[...,0,0]=b[...,0,0]=z[:,0,0]*.2
half=zero+q.new_tensor([0.,0.,.5])
close(score(half,-half)['B'],math.hypot(.1*s[0],.5*s[2]))
close(score()['F'],0)
pair=torch.stack([x,y]).float().repeat(2,1,1,1,1)
b[0,:,2,0]=.7
b[1,:,1,1]=-1
out=rectify_scan(pair,b.float())
torch.testing.assert_close(out[1,0],(x.float()+.2*z.float()+.7*(y.float()/8-1)).clamp(0,20))
torch.testing.assert_close(out[1,1],(y.float()-(x.float()/10-1)).clamp(0,16))
torch.testing.assert_close(out,m.ref_rectify_scan(pair,b.float()))
print('Analytic volume, strain, confidence, transfer, normalized round trip, scanner and interpolation tests passed.')
