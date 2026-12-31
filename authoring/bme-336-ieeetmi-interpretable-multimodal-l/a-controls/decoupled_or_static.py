"""Weighted landmark pose shared over the cycle, blended repeat mean."""
import numpy as np
from operators import register

def process(data):
    poses=[]
    for v in range(2):
        x,y=(data['anchors'][v]-23.5).T
        A=np.stack([np.c_[x,-y,np.ones(3),np.zeros(3)],
                    np.c_[y,x,np.zeros(3),np.ones(3)]],axis=1).reshape(-1,4)
        for obs,s in zip(data['observed'][v],data['sigma'][v]):
            at=A.T/np.repeat(s**2,2)
            reg=np.diag([800,125,.1,.1])
            p=np.linalg.solve(at@A+reg,at@(obs-23.5).flatten()+reg[:,0])
            t=np.clip(np.arctan2(p[1],p[0]),-.28,.28)
            p[:2]=np.clip(np.linalg.norm(p[:2]),.93,1.07)*np.array([np.cos(t),np.sin(t)])
            p[2:]=np.clip(p[2:],-10,10)
            poses.append([p]*10)
    poses=np.array(poses).reshape(2,2,10,4)
    mean=register(data,poses).mean(1)
    return poses,(.68*data['prior']+.32*mean).clip(0,1)-mean
