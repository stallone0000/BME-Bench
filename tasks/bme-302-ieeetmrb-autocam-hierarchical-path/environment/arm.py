"""Registered table frame. Lengths in metres."""
import numpy as np
from scipy.spatial.transform import Rotation

BASE = np.eye(4)
BASE[:3,:3] = [[-1,0,0],[0,.5,np.sqrt(.75)],[0,np.sqrt(.75),-.5]]
BASE[:3,3] = [0,-.215,.145]
PICKUP = np.eye(4)
PICKUP[2,3] = .045
HOME = np.array([0.,0.,.15,0.,0.,0.])
STEP = np.array([.032,.030,.0045,.065,.070,.070])
ACC = np.array([.007,.006,.0010,.012,.014,.014])

class Arm:
    def fk_prograsp_420093(self,q):
        q = np.asarray(q)
        shaft = Rotation.from_euler("YX", q[...,:2]).as_matrix()
        wrist = Rotation.from_euler("ZYX", q[...,3:]).as_matrix()
        T = np.broadcast_to(np.eye(4), q.shape[:-1]+(4,4)).copy()
        T[...,:3,:3] = shaft @ wrist
        T[...,:3,3] = shaft[...,:,2]*q[...,2,None]
        return T

def camera(q):
    return BASE @ Arm().fk_prograsp_420093(q) @ PICKUP
