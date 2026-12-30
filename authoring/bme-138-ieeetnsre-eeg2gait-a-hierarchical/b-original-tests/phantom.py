"""Session-specific moving-montage walking phantom. No external recordings."""
import numpy as np

# cadence, swing modulation, shear, noise, missing fraction, bursts, nuisance
REGIMES = [
    (.90,.14,3.4,.81,.14, .07,1.2),  # slow, loose
    (1.26,.16,2.5,.89,.11, .08,1.4), # fast, impacts
    (1.02,.25,3.1,.78,.17, .09,1.1), # acceleration
    (1.13,.19,4.2,.76,.15, .08,1.2), # cap creep
    (1.04,.18,3.1,.88,.24, .07,1.1), # packets
    (1.10,.15,2.7,.93,.12, .11,1.4), # cable
    (1.03,.18,3.4,.83,.13, .08,2.5), # eye movement
    (.96,.15,3.6,.89,.18, .08,1.8),  # right attenuation
    (1.07,.18,3.7,.86,.17, .09,1.3), # left attenuation
    (1.12,.16,3.3,.94,.16, .08,1.8), # electrode noise
    (1.00,.21,3.7,.83,.17, .10,1.5), # rapid displacement
    (1.09,.21,3.4,.88,.19, .10,1.6), # compound
]

def generate(r, seed, length=1100):
    g = np.random.default_rng(seed)
    base, mod, slip, noise, missing, pops, clutter = REGIMES[r]
    t = np.arange(length)*.01
    def wave(hz):
        return np.sin(2*np.pi*hz*t + g.uniform(-np.pi,np.pi))
    xy = np.array([(x,y) for y in range(-3,4) for x in range(-4,5)
                   if abs(x)+abs(y)<7],float)*22 + g.normal(0,1,(59,2))
    rho = np.linalg.norm(xy,axis=1)/94
    xyz = np.c_[xy*np.sinc(rho[:,None]/np.pi),94*np.cos(rho)]
    # Smooth equivalent cortical generators on tangent coordinates.
    centers = np.array([(x,y) for y in (-40,0,40) for x in (-56,-18,18,56)])
    centers = centers + g.normal(0,3,centers.shape)
    delta = xy[:,None,:]-centers
    fields = np.exp(-np.sum(delta**2,axis=2)/(2*24**2))
    car = np.eye(59)-np.ones((59,59))/59
    u,s,vh = np.linalg.svd(car@fields,full_matrices=False)
    rot = np.linalg.qr(g.normal(size=(12,12)))[0]
    mix = (vh.T/s)@rot*np.tile([1.1,1.1,.78,.78,.53,.53],2)*np.sqrt(59)
    lead = car@fields@mix
    gradient = np.stack([car@(-fields*delta[:,:,k]/24**2)@mix for k in range(2)])
    x,y = xy.T/65
    nuisance = np.stack([np.ones(59),x,y,np.exp(2*y-x*x),
                         np.exp(-4*((x-.3)**2+y*y)),np.exp(-4*((x+.3)**2+y*y)),
                         np.sin(3*x+1.4*y), np.cos(3*y-.9*x)],axis=1)
    nuisance /= np.sqrt(np.mean(nuisance**2,axis=0))
    freq = base+mod*(.65*wave(.19)+.35*wave(.46))+.035*wave(.78)
    if r in [2,11]:
        freq += .08*np.tanh(5*wave(.27))
    phi = 2*np.pi*np.cumsum(freq)/100+g.uniform(0,2*np.pi)
    offsets = .16*wave(.32)+.05*wave(.86)+g.uniform(-.18,.18)
    phase = np.c_[phi,phi+np.pi+offsets]
    amp = np.column_stack([1+.15*wave(.24)+.08*wave(.51)+.035*wave(.93) for _ in range(2)])
    if r in (7,8,11):
        amp[:,r%2] *= .78
    h = phase[:,:,None]*np.arange(1,4)
    coeff = (amp[:,:,None,None]*np.stack([np.cos(h),np.sin(h)],axis=-1)).reshape(length,12)
    shift = np.stack([.6*wave(.13)+.27*wave(.39)+.13*wave(.83) for _ in range(2)],axis=1)
    if r in [3,10,11]:
        shift = .70*shift + .30*np.column_stack([np.tanh(4*wave(.28)) for _ in range(2)])
    shift *= slip
    atlas = np.array([[9,25,0],[19,-16,6],[-3,8,4],[3,4,-4],[2,-11,2],
                      [-1,3,1],[.6,4,1.8],[.4,1.8,-1],[.2,-1,1]],float)
    atlas = atlas[None,:,:]*g.uniform(.90,1.10,(2,1,3))
    j = phase[:,:,None]*np.arange(1,5)
    design = np.stack([np.cos(j),np.sin(j)],axis=-1).reshape(length,2,8)
    angles = (atlas[:,0]+amp[:,:,None]*np.einsum('nsk,skj->nsj',design,atlas[:,1:])).reshape(length,6)
    canonical = coeff@lead.T
    eeg = canonical + sum(shift[:,k,None]*(coeff@gradient[k].T) for k in range(2))
    eye = sum(18*np.exp(-((t-c)/.09)**2) for c in g.uniform(0,t[-1],5))
    activity = np.stack([6*wave(.33)+2*wave(2.3),2*wave(.62),2*wave(1.8),eye,
                         (1+.45*np.sin(phi))*wave(10.3),wave(19.4),
                         1.5*np.cos(phi*2+.5),1.4*wave(.41)],axis=1)
    eeg += clutter*activity@nuisance.T
    sigma = noise*g.uniform(.75,1.25,59)
    if r==9:
        sigma[g.choice(59,10,replace=False)] *= 2
    eeg += g.normal(size=eeg.shape)*sigma
    # Transient sparse contact artifacts and gaps, independent of component phase.
    def islands(fraction,width):
        a = np.zeros_like(eeg)
        for _ in range(round(eeg.size*fraction/width)):
            start = g.integers(length)
            end = min(length,start+g.integers(2,2*width))
            a[start:end,g.integers(59)] += g.choice([-1,1])*g.uniform(6,26)
        return a
    eeg += islands(pops,14 if r in (5,11) else 7)
    eeg[islands(missing,33)!=0] = np.nan
    if r in (4,9,11):
        for _ in range(4):
            start = g.integers(length-35)
            eeg[start:start+30,g.choice(59,15,replace=False)] = np.nan
    # Intermittent failure of the high-density acquisition banks.
    if r in (1,2,4,5,7,8,9,11):
        for anchor in range(135,length-75,210):
            start = anchor + g.integers(-40,40)
            width = g.integers(23,37)
            eeg[start:start+width,g.choice(59,48,replace=False)] = np.nan
    return (eeg,xyz,lead,gradient,nuisance,sigma,atlas),(shift,canonical,angles)
