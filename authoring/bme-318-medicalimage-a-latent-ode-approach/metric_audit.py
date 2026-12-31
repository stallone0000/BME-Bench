import numpy as np
from modules import anatomy, dynamics, decode, MEAN, topology
from cohort import valid, volume, GRID
from assess import metrics
ed, fields=anatomy(np.ones(2))
bank=dynamics([70])[0]
case=dict(ed=ed,fields=fields,bank=bank)
target=decode(ed,fields,bank,MEAN,GRID)
faces=topology()
edges=np.concatenate([faces[:,[k,(k+1)%3]] for k in range(3)])
assert len(np.unique(edges,axis=0))==len(edges)
assert set(map(tuple,edges))==set(map(tuple,edges[:,::-1]))
assert 74-len(edges)//2+len(faces)==2
print('oriented closed topology each chamber',faces.shape)
v=volume(target)
print('ED mL',v[0], 'EF',1-v.min(0)/v[0])
assert valid(target)
flat=target.copy()
flat[9,1,:,:]=0
assert not valid(flat)
clk=np.zeros((6,2))
err,ok=metrics(case,target,clk,MEAN,clk)
print('self residual',err)
assert ok and err.max()<1e-5
p=clk.copy()
p[:,0]=.002
err,ok=metrics(case,target,clk,MEAN,p)
assert not ok and abs(err[-1]-2)<1e-10
p[3:,0]*=-1
err,ok=metrics(case,target,clk,MEAN,p)
assert ok and abs(err[-1]-2)<1e-10
print('flat cavity and uncentered clocks rejected, 2 milli-beat residual verified')
