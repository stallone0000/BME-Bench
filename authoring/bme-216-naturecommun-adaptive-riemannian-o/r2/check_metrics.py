import math
import sys
sys.path.insert(0, '/tests')
import torch
import verify_bme216 as m
from sensor import rectify_scan

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8), (a,b)

s=(.16,.17,.4)
z,y,x=torch.meshgrid(*[torch.arange(n,device='cuda',dtype=torch.float64) for n in (13,17,21)],indexing='ij')
q=torch.stack((x,y,z),-1)
zero=q*0
for u,det in [(zero,1.),(q*.2,1.2**3),(torch.stack((y*.2,x*-.3,z*.1),-1),1.06*1.1),(q*q.new_tensor([-2.,0,0]),-1.)]:
    for val in m.cell_volume_ratios_minmax(u):
        close(val,det)

a=q.new_zeros(3,2,13,2)
b=a[0].clone()
u=zero+q.new_tensor([0,1.,-1.])
mag=math.hypot(s[1],s[2])
for field,rev,expected in ((zero,zero,[0]*6),(u,-u,[mag,mag,0,0,0,0]),(u,zero,[mag,mag,0,0,mag,0])):
    for actual,want in zip(m.compute_metrics(field,rev,zero,a,b,s).values(),expected):
        close(actual,want)
strain=m.compute_metrics(q*.1,zero,zero,a,b,s)
close(strain['C'],3*math.log(1.1))
close(strain['D'],math.sqrt(3)*.105)
a[2,0,:,0] = 1.
r=m.compute_metrics(zero,zero,zero,a,b,s)
close(r['B'],s[0])
close(r['F'],s[0]/6)
a.zero_()
a[...,0]=b[...,0]=z[:,0,0]*.2
half=zero+q.new_tensor([0.,0.,.5])
r=m.compute_metrics(half,-half,zero,a,b,s)
close(r['B'],math.hypot(.1*s[0],.5*s[2]))
close(r['F'],0)
pair=torch.stack([x,y]).float().repeat(2,1,1,1,1)
b.zero_()
b[0,:,0]=1
b[1,:,1]=-1
out=rectify_scan(pair,b.float())
torch.testing.assert_close(out[1,0],(x.float()+1).clamp_max(20))
torch.testing.assert_close(out[1,1],(y.float()-1).clamp_min(0))
print('Analytic volume, strain, transfer, round trip, scanner and interpolation tests passed.')
