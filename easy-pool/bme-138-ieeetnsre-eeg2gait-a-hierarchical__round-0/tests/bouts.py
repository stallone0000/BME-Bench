import numpy as np

names = ('slow','sprint','ramp','asymmetry','lateral','fore_aft','ocular',
         'contacts','sector_loss','packet_loss','heteroscedastic','mixed')
t = np.arange(1100)/100

def harmonics(p,k):
    x = p[...,None]*np.arange(1,k+1)
    return np.stack((np.cos(x), np.sin(x)),axis=-1).reshape(len(t),2,2*k)

def bout(j):
    r = j//4
    g = np.random.default_rng([830911,j])
    def wave(f):
        return np.sin(2*np.pi*f*t+g.uniform(0,2*np.pi))
    step = np.tanh((t-g.uniform(3,8))/.43)
    rate = [.72,1.44,1.08,1.04,1.12,.97,1.15,1.22,.91,1.12,1.18,1.03][r]
    p = g.uniform(-np.pi,np.pi)+2*np.pi*np.cumsum(
        rate+.092*wave(.31)+.05*wave(.65)+(.31 if r==2 else .035)*step)/100
    shift = (.29 if r==3 else g.uniform(-.18,.18))+.105*wave(.34)+.057*wave(.69)
    phase = np.column_stack((p,p+np.pi+shift))
    amp = np.column_stack([(.72 if r==3 and s else g.uniform(.86,1.04))
                           +.097*wave(.27)+.051*wave(.58)+.043*step for s in range(2)])
    z = (amp[...,None]*harmonics(phase,3)).reshape(len(t),12)
    atlas = np.array([[12,26,-1],[18,-15,5],[7,16,-6],[2,7,-3],[-3,-8,4],
                      [1,-3,1],[1,2,-2],[.4,1,.6],[-.5,1,.7]])
    atlas = atlas*g.uniform(.88,1.08,(2,9,3))
    y = (atlas[:,0]+amp[...,None]*(harmonics(phase,4).transpose(1,0,2)
         @atlas[:,1:]).transpose(1,0,2)).reshape(len(t),6)
    d = np.column_stack([g.uniform(-.7,.7)+1.38*wave(.14)+.56*wave(.43)
         +.29*wave(.77)+(1.22 if r==4+s else .44)*step for s in range(2)])
    assert abs(d).max()<5 and abs(y).max()<95 and abs(np.diff(y,axis=0)).max()<7
    # Jittered geodesic cap, spatially correlated maps and analytic derivatives.
    h = (g.permutation(59)+.5)/59
    a = h*59*2.399963+g.normal(0,.038,59)
    xyz = 91*np.column_stack((np.sqrt(1-h*h)*np.cos(a),np.sqrt(1-h*h)*np.sin(a),h))
    k = g.normal(size=(84,3))*.038
    b = xyz@k.T+g.uniform(0,2*np.pi,84)
    weights = g.normal(size=(84,12))*.23
    lead = np.cos(b)@weights
    lead -= lead.mean(0)
    grad = np.array([(-np.sin(b)*v)@weights for v in k.T[:2]])
    grad -= grad.mean(1,keepdims=True)
    maps = np.cos(b)@g.normal(size=(84,8))*.16
    maps[:,0] = 1
    maps[:,1] = np.exp((xyz[:,1]-90)/26)
    bg = np.array([wave(f) for f in (.12,.47,9,12,19,6,4,1.1)]).T*5
    bg[:,2] += 6*z[:,0]
    bg[:,1] += (95 if r==6 else 24)*np.maximum(0,wave(.42))**40
    sigma = g.uniform(.26,.53,59)
    if r==10:
        sigma[::3] *= 3
    eeg = z@lead.T+bg@maps.T+g.normal(size=(len(t),59))*sigma
    for u in range(2):
        eeg += d[:,u,None]*(z@grad[u].T)
    for _ in range(95 if r in (7,11) else 34):
        i = g.integers(1100)
        eeg[i:i+g.integers(3,23),g.integers(59)] += g.normal()*17
    for _ in range(19 if r in (8,11) else 8):
        i = g.integers(1100)
        ids = np.linalg.norm(xyz-xyz[g.integers(59)],axis=1).argsort()
        eeg[i:i+g.integers(15,75),ids[:g.integers(6,20)]] = np.nan
    for i in (np.arange(105,1040,146) if r in (9,11) else [366,828]):
        eeg[i:i+(14 if r==9 else 8),g.choice(59,49,replace=False)] = np.nan
    return (eeg,xyz,lead,grad,maps,sigma),atlas,(d,z@lead.T,y)
