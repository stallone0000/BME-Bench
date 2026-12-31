"""Kinematic dimensions extracted from the articulated model."""
from pathlib import Path
import numpy as np

BASE = np.stack([np.eye(4), np.loadtxt(Path(__file__).with_name('base.txt'))])
XYZ = np.array([[0,0,.333], [0,0,0], [0,-.316,0], [.0825,0,0],
                [-.0825,.384,0], [0,0,0], [.088,0,0]])
ROLL = [0,-1,1,1,-1,1,1]
RADII = np.array([.072,.066,.061,.062,.055,.052,.041])
DT = .1
BALL = .030

def frames(q):
    """(T,14) -> nodes (T,2,8,3), axes and origins (T,2,7,3)."""
    angles = q.reshape(-1,2,7)
    c,s = np.cos(angles),np.sin(angles)
    R,p = BASE[:,:3,:3],BASE[:,:3,3]
    nodes = [np.broadcast_to(p,(len(q),2,3))]
    origins,axes = [],[]
    for i,(offset,k) in enumerate(zip(XYZ, ROLL)):
        p = p+R@offset
        origins.append(np.broadcast_to(p,nodes[0].shape))
        if i in (0,2,3,4,6):
            nodes.append(origins[-1])
        R = R@np.array([[1,0,0],[0,1-abs(k),-k],[0,k,1-abs(k)]])
        axes.append(np.broadcast_to(R[...,2],nodes[0].shape))
        x,y,z = (R[...,j] for j in range(3))
        C,S = c[...,i,None],s[...,i,None]
        R = np.stack([x*C+y*S,y*C-x*S,np.broadcast_to(z,nodes[0].shape)],-1)
    nodes.extend([p+.107*R[...,2],p+.2104*R[...,2]])
    return tuple(np.stack(v,2) for v in (nodes,axes,origins))
