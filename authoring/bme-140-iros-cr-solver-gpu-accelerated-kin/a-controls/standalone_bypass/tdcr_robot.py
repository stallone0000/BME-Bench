"""Independent exponential-coordinate arc and actuator code."""
import numpy as np
from scipy.spatial.transform import Rotation


class TDCRRobot:
    a = 2*np.pi*np.arange(3)/3
    tendon_positions = 2.4*np.stack((np.cos(a),np.sin(a)))

    @staticmethod
    def respond(x,c):
        lag = c['lag'][...,None]
        v = x + lag*(np.concatenate([x[:1],x[:-1]])-x)
        return (c['gain'] @ v[...,None])[...,0]+c['bias']

    @staticmethod
    def build_transform(q,f):
        x,y = np.moveaxis(q,-1,0)
        phi = np.stack((-y,x,y*0),-1)[...,None,:]*f[...,None]
        r = Rotation.from_rotvec(phi.reshape(-1,3)).as_matrix().reshape(phi.shape[:-1]+(3,3))
        angle = np.linalg.norm(phi,axis=-1)
        scale = 17.5*f**2*np.sinc(angle/(2*np.pi))**2
        t = np.stack([scale*x[...,None],scale*y[...,None],35*f*np.sinc(angle/np.pi)],-1)
        result = np.broadcast_to(np.eye(4),phi.shape[:-1]+(4,4)).copy()
        result[...,:3,:3] = r
        result[...,:3,3] = t
        return result

    @classmethod
    def forward_kinematics(cls,q):
        poses = cls.build_transform(q,np.linspace(0,1,10))
        pieces = [poses[...,0,:,:,:]]
        for k in range(1,4):
            pieces.append(pieces[-1][...,-1:,:,:] @ poses[...,k,1:,:,:])
        return np.concatenate(pieces,axis=-3)
