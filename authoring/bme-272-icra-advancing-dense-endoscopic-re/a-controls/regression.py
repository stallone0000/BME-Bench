"""Analytic control with no chromatic information for gain initialization."""
import numpy as np
from scipy.spatial.transform import Rotation
from renderer import lift
import tracking
import mapping

h, w = 48, 64
K = np.array([[56.,0.,31.5],[0.,56.,23.5],[0.,0.,1.]])
y, x = np.mgrid[:h,:w]
u, v = (x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1]
assert np.linalg.matrix_rank(tracking.basis(u,v).reshape(-1,6)) == 6
surface = 38 + 1.5*np.sin(.19*x+.07*y) + np.cos(.36*y-.14*x)
gray = .5 + .22*np.sin(.33*x+.09*y) + .21*np.cos(.23*y-.14*x) + .055*np.sin(.7*x+.6*y)
assert gray.min() < .07 and gray.max() > .93
gain = np.array([1.,.83,1.11,.76,.89,1.05,.91])
bias = np.array([0.,.06,-.025,.075,.025,.01,.04])
frames = []
for i,(g,b) in enumerate(zip(gain,bias)):
    z = 1/(1/surface - (i/6)*(3*(u*u-v*v)+2*u*v)/1600)
    rgb = np.repeat((g*gray+b)[...,None],3,axis=2)
    rgb[(x-9-7*i)**2+(y-20)**2<8] += .55
    frames.append(lift(z, rgb.clip(0,1), K))
args = [np.stack(a) for a in zip(*frames)]
prior = np.tile(np.eye(4), (7,1,1))
prior[1:,:3,:3] = Rotation.from_euler('y', 2.5, degrees=True).as_matrix()
prior[1:,0,3] = 2.
poses,state = tracking.track(*args,K,prior)
poses,z,rgb = mapping.update(*args,K,poses,state)
gain_err = np.max(abs(np.array([f['gain'] for f in state[0]]) - gain))
bias_err = np.max(abs(np.array([f['offset'] for f in state[0]]) - bias))
pos = np.linalg.norm(poses[:,:3,3],axis=1).max()
ang = np.degrees(Rotation.from_matrix(poses[:,:3,:3]).magnitude()).max()
color = np.sqrt(np.mean((rgb-gray[...,None])**2))
print(dict(gain=gain_err, bias=bias_err, mm=pos, deg=ang, color=color))
assert gain_err < .03 and bias_err < .015
assert pos < .2 and ang < .3 and color < .01
