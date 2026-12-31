"""Independent geometric insertion, with no edits to the controller."""
import numpy as np
from scipy.spatial.transform import Rotation

def plan(path, initial, load, excitation, sensors, preload):
    z = np.diff(path,axis=0)
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    frames = [initial]
    q = np.zeros((len(path),6))
    for i,v in enumerate(z,1):
        old = frames[-1]
        d = np.cross(old[:,2],v)
        angle = np.arctan2(np.linalg.norm(d),old[:,2]@v)
        frames.append(Rotation.from_rotvec(d/np.sinc(angle/np.pi)).as_matrix()@old)
        bend = 4*(old.T@v)[:2]
        q[i] = np.tile(bend,3)
    dense = np.stack([np.interp(np.arange(len(load)),np.arange(len(q))*4,c) for c in q.T],1)
    return q,np.stack(frames),dense@np.linalg.lstsq(sensors,excitation,rcond=None)[0]
