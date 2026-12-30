import numpy as np

# Label, base bpm, slope, modulation, noise, loss, camera lag, blur, glint radius
DESIGNS = [
 ('reference',76,1,3,2,.04,.1,.22,1),
 ('slow',54,-1,3,3,.12,.35,.45,2),
 ('rapid',155,4,5,3.6,.15,.75,.65,2),
 ('deceleration',124,-10,4,3,.2,.55,.55,2),
 ('acceleration',98,11,5,3.5,.1,.4,.45,2),
 ('specular',94,-2,4,3,.15,.5,.52,4),
 ('asynchronous',119,3,4,3,.18,1.45,.85,2),
 ('low_light',105,-3,3,5.8,.25,.3,.4,2),
 ('interrupted',89,4,4,3,.15,.3,.45,2),
 ('visible_fade',111,-4,3,3,.25,.6,.5,2),
 ('infrared_drift',138,-5,4,4,.22,.65,.65,3),
 ('mixed',83,5,5,4,.27,.9,.7,3),
]
def generate(j,i):
    name,b,s,m,noise,loss,lag,width,radius = DESIGNS[j]
    rng = np.random.default_rng([471133,j,i])
    u = rng.uniform
    t = np.arange(160)/30
    x = t-2.65
    y,a = np.indices((16,16))
    zone = rng.permutation(4)[(a>=8+(y%3-1)).astype(int)+2*(y>=8)]
    b += u(-4,4)
    w = 2*np.pi*u(.21,.36)
    h,p = u(0,2*np.pi,2)
    rate = b+s*x+m*np.sin(w*x+h)
    delays = rng.permutation([-1.5,-.5,.5,1.5])*u(.023,.04)
    d = x[:,None]-delays
    phase = p+np.pi/30*(b*d+s*d*d/2-m*np.cos(w*d+h)/w)
    q = np.sin(phase)
    for k,lo,hi in [(2,.15,.31),(3,.045,.13)]:
        q += u(lo,hi,4)*np.sin(k*phase+u(-np.pi,np.pi,4))
    q *= u(.72,1.26,4)*(1+.11*np.cos(1.5*d+p)+.05*np.sin(d+u(0,6,4)))
    flat = u(.32,.68,(16,16,4))
    sensitivity = u(.65,1.4,flat.shape)*[1.65,4.4,2.35,2.8]
    modes = np.zeros((*flat.shape,6))
    modes[:,:,:3,0] = 1
    modes[:,:,:3,1] = (a[:,:,None]-7.5)/8
    modes[:,:,:3,2] = (y[:,:,None]-7.5)/8
    modes[:,:,:3,3] = [-.7,.15,1]
    modes[:,:,3,4] = 1
    modes[:,:,3,5] = (a-y)/16
    shutter = []
    for sign in [1,-1]:
        center = np.arange(160)+sign*lag*(.63+.37*np.sin(1.9*t+p))
        weights = np.exp(-.5*((np.arange(160)-center[:,None])/(width*(1+.16*sign)))**2)
        shutter.append(weights/weights.sum(1,keepdims=True))
    shutter = np.array(shutter)
    field = (shutter@q)[:, :, zone]
    clean = np.stack([field[0]]*3+[field[1]],axis=-1)*sensitivity
    light = rng.normal(0,4,(160,6))+10*np.sin(t[:,None]*u(1,16,6)+u(0,6,6))
    sigma = noise*u(.6,1.45,clean.shape)
    if j==9:
        sigma[:,:,:,:3] *= (1+2*np.exp(-x*x))[:,None,None,None]
    if j==10:
        sigma[:,:,:,3] *= np.linspace(.5,4,160)[:,None,None]
    density = clean+np.einsum('tk,abck->tabc',light,modes)
    density += rng.normal(size=clean.shape)*sigma
    for k in range(160):
        mask = (a-8-5*np.cos(t[k]*3+p))**2+(y-8-6*np.sin(t[k]*2+h))**2 < radius**2
        density[k,mask] -= u(12,55)*np.array([1,.9,.8,.57])
    bad = rng.random(clean.shape)<.012
    density[bad] += rng.normal(0,38,bad.sum())
    missing = rng.random(clean.shape)<loss
    if j==8:
        missing[[0,38,39,95,96,159]] = True
    if j==11:
        missing[90:103,zone==i,:3] = True
    video = flat*np.exp(-density/1000)
    video[missing] = sigma[missing] = 0
    assert video.max()<1 and np.max(abs(q))<3 and 40<=rate.min()<=rate.max()<=200
    return dict(video=video,sigma=sigma,zone=zone,flat=flat,sensitivity=sensitivity,
                shutter=shutter,modes=modes), q, rate[20:-20]
