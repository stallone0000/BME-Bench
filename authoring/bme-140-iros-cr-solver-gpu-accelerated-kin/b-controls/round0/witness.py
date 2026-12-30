import numpy as np,json
from fixtures import generate
from physics import score,response,poses,lengths,orders,names,limits,local,pool
from arm.tdcr_robot import TDCRRobot as Robot
scans=[]
p=[]
for i in range(12):
    c,u=generate(i)
    assert max(abs(u[0]-c['start']).max(),abs(u[-1]-c['goal']).max())==0
    lag=c['lag'][...,None]
    q=(c['gain']@((1-lag)*u+lag*np.concatenate((u[:1],u[:-1])))[...,None])[...,0]+c['bias']
    disks=Robot.forward_kinematics(q)
    assert np.max(abs(poses(response(u,c))-disks))<1e-8
    assert np.max(abs(lengths(u)-Robot.calculate_tendon_lengths(u)))<1e-8
    m,power=score(c,u)
    assert all(m[k]<=v for k,v in {**limits,**dict(zip(names,local))}.items())
    assert min(m['obstacle'],m['selfgap'])>=.54
    m['knot_gap']=(np.linalg.norm(disks[:,:,: ,None,:3,3]-c['centers'][:,None],axis=-1)-c['radii']-3.5).min()
    scans.append(m)
    p.append(power)
pooled=np.mean(p,axis=0)**(1/orders)
assert (pooled<=pool).all()
print(json.dumps(scans+[dict(zip(names,pooled))],indent=2))
