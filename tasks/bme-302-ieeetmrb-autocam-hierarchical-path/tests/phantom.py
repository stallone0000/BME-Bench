import numpy as np
from scipy.spatial.transform import Rotation
from arm import camera,HOME

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

# excursion, weave, elevation, twist, pitch, speed, ledge, drift, blind span
profiles = [
 (32,10,10,.24,.23,1.0,34,5, 6),
 (42, 8, 8,.33,.16,1.1,38,4, 4),
 (24,19,12,.21,.32,1.2,44,6, 8),
 (38,12, 8,.28,.27,1.3,39,7,11),
 (27,12,18,.34,.29,1.1,40,6, 8),
 (40,15,13,.18,.27,1.2,46,4,10),
 (34,17,10,.41,.19,1.2,35,8, 6),
 (31,14,15,.29,.36,1.0,42,6,13),
 (28,13,10,.25,.25,1.5,43,5, 7),
 (38,10,13,.32,.24,1.4,37,8,12),
 (36,17,16,.31,.23,1.2,45,6, 5),
 (39,13,12,.36,.32,1.3,41,7, 9),
 (30,12,10,.25,.20,1.1,37,3, 4)]

def scene(k,j,seed):
    r = np.random.default_rng([seed,k,j])
    A,B,C,D,E,f,h,drift,gap = profiles[k]
    N = 112
    T = camera(HOME)
    p0,z = T[:3,3]+.11*T[:3,2], T[:3,2]
    t = np.linspace(0,1,N)
    # eased out-and-back with varying speed
    u = 2*np.pi*t
    s = u + .19*np.sin(3*u+j) + .072*np.sin(6*u+k)
    w = np.minimum(1,np.minimum(t,1-t)*8)
    w = (.5-.5*np.cos(np.pi*w))
    l = 1.4*f*s + .7*j + .2*k + r.uniform(-.05,.05)
    side = (-1)**j
    p = p0 + w[:,None]*.001*np.column_stack((
        side*A*np.sin(l),B*np.sin(2*l+.4*k),C*np.cos(2*l+.7*j)))
    yaw = side*w*D*np.sin(1.6*l+.6*j)
    pitch = np.pi/6 + w*E*np.cos(2*l+.5*k)
    n = np.column_stack((np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)))
    x = unit(np.cross([0,0,1],-n))
    R = np.stack([x,n,np.cross(x,n)],axis=2) @ Rotation.from_euler('y',.65*np.sin(l[:,None])).as_matrix()
    tool = np.tile(np.eye(4),(N,1,1))
    # slow flex with backlash and fast encoder noise
    b = np.column_stack([np.sin(u*freq+off) for freq,off in zip(
        r.uniform(.5,1.45,6),r.uniform(0,2*np.pi,6))])
    b += r.normal(0,.35,6)
    b += .45*np.tanh((t[:,None]-.51)*28)*r.choice([-1,1],6)
    tool[:,:3,:3] = Rotation.from_rotvec(.006*b[:,3:]*drift+r.normal(0,.006,(N,3))).as_matrix() @ R
    tool[:,:3,3] = p-.033*R[:,:,2]+.001*drift*b[:,:3]+r.normal(0,.00055,(N,3))
    if k == 12:
        # Vibration under the port support, varying with motion speed.
        jitter = .00082*(1+.28*np.abs(np.cos(2*l)))
        tool[:,:3,3] += r.normal(size=(N,3))*jitter[:,None]
    fix = np.column_stack([p+r.normal(0,.0008,(N,3)),unit(n+r.normal(0,.014,(N,3)))])
    bad = r.choice(np.arange(3,N-3),size=8,replace=False)
    fix[bad,:3] += r.normal(0,.010,(8,3))
    fix[bad,3:] = unit(fix[bad,3:]+r.normal(0,.15,(8,3)))
    fix[r.random(N)<.23] = np.nan
    for start in [20+j,68+k]:
        fix[start:start+gap] = np.nan
    # Delayed camera frames, including a queue-depth transition.
    cut = r.integers(39,73)
    delays = r.integers(0,5,2)
    src = np.arange(N)-np.where(np.arange(N)<cut,*delays)
    fix = fix[np.maximum(src,0)]
    fix[src<0] = np.nan
    box = np.array([[-.036,-.053,-.08],[.036,.090,h*.001]])
    return dict(tool=tool,fix=fix,box=box),p,n
