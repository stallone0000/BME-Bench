import numpy as np
from arm import HOME, STEP, ACC, camera, BASE, PICKUP
from geometry import orient_camera
from costComputation import TrackingCost

def evaluate(q,obs,p,n):
    c = TrackingCost()
    assert q.shape == (len(p),6) and np.isfinite(q).all()
    if np.any(abs(q)>10):
        raise ValueError('joint range')
    qs = np.vstack([HOME,HOME,q])
    dq = np.diff(qs,axis=0)
    acc = np.diff(dq,axis=0)/ACC
    path = (qs[1:-1,None]+np.arange(1,5)[None,:,None]/4*dq[1:,None]).reshape(-1,6)
    T = camera(path)
    pos = T[:,:3,3]
    lo,hi = obs['box']
    p0 = camera(HOME)[:3,3]+.11*camera(HOME)[:3,2]
    full = np.vstack([p0,p])
    pp = (full[:-1,None]+np.arange(1,5)[None,:,None]/4*np.diff(full,axis=0)[:,None]).reshape(-1,3)
    d = pp-pos
    local = np.einsum('nij,ni->nj',T[:,:3,:3],d)
    frame = pos[3::4]
    checks = dict(
        bounds=max((q-c.jointsUpperBounds).max(),(c.jointsLowerBounds-q).max()),
        speed=abs(dq/STEP).max()-1,
        accel=abs(acc).max()-1,
        cart=np.linalg.norm(np.diff(np.vstack([camera(HOME)[:3,3],frame]),axis=0),axis=1).max()-.015,
        floor=.018-pos[:,2].min(),
        box=-np.maximum(lo-pos,pos-hi).max(1).min(),
        side=.35-T[:,1,2].min(),
        range=.08-np.linalg.norm(d,axis=1).min(),
        fov=(abs(local[:,:2])-local[:,2:]*np.tan(np.deg2rad([31.1,24.4]))).max())
    aim,dist,level,loss = [],[],[],[]
    for row,point,normal in zip(q,p,n):
        R = np.eye(4)
        R[:3,3],R[:3,1] = point,normal
        c.initializeConditions(HOME,orient_camera(R),R,np.eye(4),np.zeros(3),BASE,PICKUP,
            distanceReg=25,orientationReg=30,positionReg=15,desiredDistance=.11)
        wrist = c.ECM_T_PSM(row)
        aim.append(np.degrees(np.arccos(np.clip(1-.5*c.centroidAngleError(wrist),-1,1))))
        dist.append(c.distanceError(wrist)*1000)
        level.append(np.degrees(np.arcsin(np.clip(c.perpendicularToFloorError(wrist),0,1))))
        loss.append(c.computeCost(row)*1000)
    return np.array([np.mean(aim)]+[np.mean(np.square(a)) for a in (dist,level,acc)]+[np.mean(loss)]),checks
