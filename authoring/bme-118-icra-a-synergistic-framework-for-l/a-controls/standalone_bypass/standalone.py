"""Independent constant-curvature inverse controller."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def backbone(command):
    frame = Rotation.identity()
    points = [np.zeros(3)]
    for length,x,y in command.reshape(3,3):
        turn = Rotation.from_rotvec(np.array([-y,x,0])/140)
        for _ in range(10):
            frame = frame*turn
            points.append(points[-1]+frame.apply([0,0,(50+length)*.1]))
            frame = frame*turn
    return np.array(points)

def step(q,goal):
    limit = np.tile([12.,7.,7.],3)
    rate = np.tile([1.6,.72,.72],3)
    loss = lambda x: np.r_[backbone(x)[-1]-goal, .3*(x-q)/rate]
    return least_squares(loss,q,bounds=(np.maximum(-limit,q-rate),np.minimum(limit,q+rate))).x

if __name__=='__main__':
    q = np.zeros(9)
    for g in np.linspace([0.,0.,150.],[30.,0.,128.],15):
        q = step(q,g)
    print(backbone(q)[-1])
