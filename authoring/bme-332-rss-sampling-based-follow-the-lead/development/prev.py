import numpy as np
from scipy.spatial.transform import Rotation
from src.MasterClass import Controller, instrument
from src.utils.CurveUtils import compute_shape_distance_fast


def route(i, rng):
    # Dimensionless curvature components per section, sampled at edge midpoints
    s = (np.arange(12)+.5)/12
    a, b, c, d = [
        (.80,.13,.32,.12), (.98,.10,-.35,.20),
        (.73,.25,1.25,.30), (.89,-.18,-1.35,-.32),
        (.20,.97,.40,.29), (-.16,1.05,-.56,.24),
        (.32,.88,1.45,-.43), (.12,-.96,-1.62,.50),
        (.52,-.58,.84,-.65), (-.41,.71,-1.19,.51),
        (.32,.75,1.02,-.45), (-.26,-.85,1.35,.48)
    ][i]
    x = a + b*np.cos((1 if i<8 else 2)*np.pi*s)
    y = d*np.sin(2*np.pi*s)
    if i>=10:
        x = np.repeat(x.reshape(3,4).mean(1),4)
        y = np.repeat([d,-d,1.2*d],4)
    bend = (x+1j*y)*np.exp(1j*(c*s+rng.uniform(-np.pi,np.pi)))
    bend *= rng.uniform(.96,1.04)
    frame = Rotation.random(random_state=rng)
    r0 = frame.as_matrix()
    points = [rng.uniform(-60,60,3)]
    for v in bend:
        half = Rotation.from_rotvec(np.array([-v.imag,v.real,0])/8)
        points.append(points[-1]+(frame*half).apply([0,0,15.625]))
        frame = frame*half*half
    return np.array(points),r0


def fixture(i, seed):
    rng = np.random.default_rng([seed,i])
    path, initial = route(i,rng)
    gain = rng.uniform(.78,.96,6)
    lag = rng.uniform(.18,.40,6)
    loss = rng.uniform(.07,.17,6)
    coupling = rng.uniform(-.042,.042,(6,6))
    coupling[np.diag_indices(6)] = gain
    radius = rng.uniform(.040,.09,6)
    friction = rng.uniform(.004,.008,6)
    sag = rng.uniform(.011,.023,6)
    decay = rng.uniform(.64,.92,6)
    travel = rng.uniform(.20,.32,6)
    stick = rng.uniform(.032,.046,6)
    def transmit(u, load):
        du = np.diff(u, axis=0, prepend=u[:1])
        effort = u@coupling.T - loss*u*load[:,None] - sag*u**3
        effort -= friction*np.tanh(du/radius)
        q = np.zeros_like(u)
        guide = np.zeros(6)
        for k in range(1,len(q)):
            effort[k] -= stick*(.6+load[k])*np.tanh((u[k]-guide)/travel)
            guide = decay*guide+(1-decay)*u[k]
            q[k] = lag*q[k-1]+(1-lag)*effort[k]
        return q
    # Slow reversals, high-rate ramps, and steps under changing load
    t = np.arange(961)
    preload = .5+.25*np.sin(t*.025)+.23*np.sin(t*.085+i)
    excite = np.stack([np.interp(t,t[::stride],np.r_[0,rng.uniform(-1.45,1.45,len(t[::stride])-1)])
                       for stride in rng.integers(8,22,6)],axis=1)
    excite += .012*rng.normal(size=excite.shape)
    excite[0] = 0
    observed = transmit(excite,preload) + rng.normal(0,.0015,excite.shape)
    bad = rng.random(excite.shape)<.018
    observed[bad] += rng.normal(0,.075,bad.sum())
    clock = np.linspace(0,1,49)
    load = .5 + .25*np.sin(clock*(5+i)+rng.uniform(0,6)) + .21*np.tanh((clock-.5)*18*(-1)**i)
    scatter = rng.normal(0,.00095,(49,6))
    scatter[0] = 0
    return (path,initial,load,excite,observed,preload), lambda u: transmit(u,load)+scatter


def mag(x):
    return np.linalg.norm(x,axis=-1)


def rms(x):
    return np.sqrt(np.mean(x**2))


def evaluate(case, plant, output):
    path, initial, *_ = case
    q, r, u = output
    for x, shp in zip(output,[(13,6),(13,3,3),(49,6)]):
        if x.shape!=shp or x.dtype!=np.float64 or not np.isfinite(x).all() or abs(x).max()>10:
            raise ValueError('array')
    if max(abs(r[0]-initial).max(),abs(q[0]).max(),abs(u[0]).max(),
           abs(r.transpose(0,2,1)@r-np.eye(3)).max(),abs(np.linalg.det(r)-1).max())>1e-7:
        raise ValueError('home/rotation')
    nominal, poses, bases = Controller().expand(path,q,r)
    actual = plant(u)
    robot = instrument()
    target = poses[:,:3,3]
    tang = np.diff(target,axis=0)
    tang = np.vstack((tang[:1],tang[:-1]+tang[1:],tang[-1:]))
    tang /= mag(tang)[:,None]
    tip, body, aim, worst = [], [], [], []
    for k,(bend,base) in enumerate(zip(actual,bases)):
        _, cloud, distal = robot.forward_kinematics_from_base(3*bend,base[:3,3],base[:3,:3])
        active = np.vstack((cloud[:16],cloud[17:33],cloud[34:]))[-1-k:]
        track = target[:k+1]
        tip.append(mag(distal[:3,3]-target[k]))
        body.append(compute_shape_distance_fast(track,active))
        aim.append(np.arccos(np.clip(tang[k]@distal[:3,2],-1.,1.)))
        worst.append(mag(active-track).max())
    B = bases[:,:3,:3]
    step = Rotation.from_matrix(B[1:]@B[:-1].transpose(0,2,1)).as_rotvec()
    xyz = bases[:,:3,3]
    acceleration = np.c_[np.diff(xyz,n=2,axis=0),60*np.diff(step,axis=0)]
    slew = mag(np.diff(u,axis=0))
    stats = [rms(np.array(tip)),np.mean(body),rms(np.array(aim)),rms(mag(acceleration)),rms(slew),rms(mag(actual-nominal))]
    safety = [mag(x.reshape(-1,2)).max() for x in (q,u,actual)]
    safety.extend([mag(actual-nominal).max(), max(tip),max(worst),mag(np.diff(xyz,axis=0)).max(),
                   mag(step).max(), slew.max()])
    return np.r_[stats,safety]
