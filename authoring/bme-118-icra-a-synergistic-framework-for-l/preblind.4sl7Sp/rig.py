import numpy as np
from paths import reference
from wbc.runtime import Frame, Firmware, RATE, LIMIT, P, C
from wbc.cosserat import CosseratRobot

# path, period, scale, yaw, payload, cable play scale, lateral load,
# actuator response, crossing height, obstacle bearing, intrusion, seed
CASES = [
    ('circle', 78, .85, .2,  5, .8, .064, .62, 82, 1.4,  4, 195),
    ('square', 76, 1.1, .9, 15, 1., .106, .52, 96, 2.2, 5, 387),
    ('ellipse', 80, .9, 1.7, 10, .9, .089, .60, 77, 3.8,  3, 219),
    ('s_shape', 96, .8, .45, 20, 1., .119, .58, 88, 4.65, 5, 822),
    ('helix', 88, 1., 2.3, 17, .8, .108, .67, 73, 3.1, 4, 108),
    ('square', 68, .98, 1.9, 8, 1., .121, .53, 74, 5.8, 5, 234),
    ('circle', 70, .80, 3.1, 20, .97, .130, .57, 93, .3, 6, 557),
    ('s_shape', 88, .75, 2.6, 14, .91, .110, .61, 76, 1.1, 5, 401),
    ('helix', 92, .96, 5., 12, 1., .128, .55, 89, 5.3, 5, 651),
    ('ellipse', 70, .81, 4.9, 19, .98, .115, .49, 90, 2.,  6, 290),
    ('square', 72, 1.02, 4.5, 18, .86, .120, .59, 84, 4.4, 6, 927),
    ('circle', 74, .92, 5.9, 12, 1., .102, .56, 80, 3.3, 5, 719)
]
APPROACH = 18
IX = np.array([1,2,4,5,7,8])


def phantom(case):
    name, T, scale, yaw, mass, play, amp, alpha, height, angle, depth, seed = case
    rng = np.random.default_rng(seed)
    ref = reference(name, T) * 1000
    ref[:, :2] = scale * ref[:, :2] @ np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    if name == 'helix':
        ref[:,2] = 118 + 15 * np.arange(T+1) / T
    else:
        ref[:,2] += 6
    goals = np.vstack([np.linspace([0,0,150], ref[0], APPROACH+1)[1:], ref[1:]])
    t = np.arange(len(goals)) - APPROACH
    zones = []
    for j in range(2):
        a = angle + j * 2.63 + .32*np.sin(.109*t + yaw + j)
        h = height - 15*j + 5*np.sin(t*.14 + j)
        r = 10 - j
        d = 14 + j - depth * np.cos(.124*t + yaw + j) + np.maximum(0,-t)*.7
        zones.append(np.stack([d*np.cos(a), d*np.sin(a), h, np.full_like(h,r)], -1))
    zones = np.stack(zones, 1)
    weight = mass*.00981
    response = np.clip(rng.uniform(-.08,.08,9)+alpha,.42,.75)
    gain, dead = np.ones(9), np.zeros(9)
    gain[IX] = rng.uniform(.91,1.09,6)
    dead[IX] = play * rng.uniform(.085,.27,6)
    bench = rng.uniform(-1,1,(C,9))*np.tile([7.,4.,4.],3)
    robot = CosseratRobot.real(tip_load=(0.,0.,-weight),threads=1)
    eff = gain * (bench - .55*np.clip(bench,-dead,dead))
    xyz = robot.shape(eff*.001)[:,10::10]*1000 + rng.normal(0,.105,(C,3,3))
    time = np.arange(len(t)+1)
    phase = yaw + time * (.091 + seed%7 * .016)
    loads = amp*np.stack([np.sin(phase), np.cos(1.33*phase)],1)
    loads[:,seed%2] += .042*np.sign(np.sin(.174*time + angle))
    noise = rng.normal(size=(len(t),3,3))*np.array([.17,.20,.33])[None,:,None]
    noise[(t+seed)%13 < 4,0] = np.nan
    noise[(t+seed)%19 < 6,1] = np.nan
    return robot, gain, dead, weight, response, bench, xyz, goals, zones, loads, noise


def gap(body, zones):
    a = body[:-1,None,:] - zones[None,:,:3]
    b = np.diff(body,axis=0)[:,None,:]
    u = np.clip(-(a*b).sum(-1)/(b*b).sum(-1),0,1)
    return (np.linalg.norm(a + u[...,None]*b,axis=-1) - zones[:,3]).min()


def episode(case, fw, run):
    robot, gain, dead, weight, response, bench, xyz, goals, zones, loads, noise = phantom(case)
    cmd, enc, state, vel = np.zeros((4,9))
    def solve(i):
        robot.set_loads((*loads[i],-weight),(0.,0.,-1.))
        return robot.shape(.001*gain*(.45*enc+.55*state))[0]*1000
    body = solve(0)
    scores, gaps, errors = [], [], []
    envelope = np.zeros(3)
    def preview(a):
        return a[np.minimum(k+np.arange(P),len(a)-1)]
    for k in range(len(goals)):
        f = Frame(k,cmd,enc,response,weight,body[10::10]+noise[k],fw.predict(enc),
                  preview(goals),preview(zones),bench,xyz)
        corr, trim = run(f)
        estimate = f.prior + corr
        if (np.abs(trim) > .85*RATE+1e-7).any():
            raise ValueError(f"trim out of bounds at {k}")
        delta = fw.drive(f,estimate) + trim
        if not np.isfinite(estimate).all() or not np.isfinite(delta).all():
            raise ValueError('nonfinite')
        if (abs(delta)>RATE+1e-7).any() or (abs(cmd+delta)>LIMIT+1e-7).any():
            raise ValueError(f'drive out of bounds at {k}')
        cmd = cmd + delta
        envelope = np.maximum(envelope, [max(abs(trim)/(.85*RATE)),max(abs(delta)/RATE),max(abs(cmd)/LIMIT)])
        enc = enc + response*(cmd-enc)
        state = np.clip(state,enc-dead,enc+dead)
        shape = np.mean(np.sum((estimate[1:]-body[1:])**2,axis=1))
        body = solve(k+1)
        clear = gap(body,zones[k])
        gaps.append(clear)
        if k >= APPROACH:
            tip = np.linalg.norm(body[-1]-goals[k])
            errors.append(tip)
            scores.append([shape,tip**2,np.mean((delta/RATE)**2),
                           np.mean(((delta-vel)/RATE)**2),max(0.,5.-clear)**2])
        vel = delta
    return np.array(scores), min(gaps), max(errors), envelope
