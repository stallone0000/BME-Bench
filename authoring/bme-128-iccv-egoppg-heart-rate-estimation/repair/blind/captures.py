import numpy as np

# Nominal bpm, excursion, motion gain, read noise, blink gain, illumination, tilt
profiles = {
 'rest': (68,5,.45,3,1,.018,.4),
 'slow': (51,5,.45,3,1,.022,.6),
 'effort': (144,10,.7,3,1,.02,.6),
 'ramp': (99,32,.7,3,1,.02,.6),
 'crossing': (94,13,1.1,3,1,.02,.6),
 'gait': (115,16,1.4,3,1,.02,.6),
 'slip': (85,10,1.2,3,1,.02,1.6),
 'flicker': (106,10,.65,3,1,.065,.6),
 'lid': (81,10,.6,3,2,.02,.7),
 'dim': (92,9,.6,6,1,.02,.6),
 'recovery': (111,28,.85,4,1,.025,.8),
 'glare': (77,10,.8,3,1,.02,.9),
}

def capture(name,j):
    base,span,motion,noise,lid,light,tilt = profiles[name]
    rng = np.random.default_rng([(530175013,870667091)[j//4],list(profiles).index(name),j%4])
    u = rng.uniform
    fs = (10,30,30,10)[j%4]
    t = np.arange(60*fs)/fs
    def phase(hz):
        return u(0,2*np.pi)+2*np.pi/fs*np.r_[0.,np.cumsum(hz[:-1])]
    def osc(freq):
        return np.sin(2*np.pi*freq*t+u(0,2*np.pi))
    trend = osc(u(.018,.038))
    if name in ('ramp','recovery'):
        trend = (1 if name=='ramp' else -1)*np.tanh((t-u(23,37))/10)
    bpm = base+u(-.8,.8)+span*trend+1.1*osc(u(.19,.32))
    assert bpm.min()>=44 and bpm.max()<=164
    p = phase(bpm/60)
    amp = 1+.105*osc(.104)+.06*osc(.241)
    def pulse(x):
        return amp*(np.sin(x)+.18*np.sin(2*x+.42)+.055*np.sin(3*x-.8))
    rates = np.array([bpm[(c-2)*fs:(c+2)*fs].mean() for c in range(4,57,2)])
    f = u(1.1,2.1)+.23*osc(.043)
    if name=='crossing': f = bpm/60+np.linspace(-.45,.45,len(t))
    stride = phase(f)
    envelope = motion*(1+.43*osc(.069))
    xyz = np.stack([np.sin(stride)+.4*osc(.73), .7*np.cos(stride)+.35*np.sin(2*stride),
                    .6*osc(1.04)+.4*np.cos(stride+.4)],1)*envelope[:,None]
    # Broadband vibration of the frame superposed on rhythmic movement.
    vibration = rng.normal(size=xyz.shape)
    xyz += .32*envelope[:,None]*vibration
    imu = xyz+[.28,9.74,-.6]+rng.normal(0,.017,xyz.shape)
    x,y,z = xyz.T
    delay = np.interp(t-.093,t,x)
    drift = np.tanh((t-29)/ (1 if name=='slip' else 7))
    # A changing standoff modulates skin return in both views. The
    # illuminated trim moves with the cameras and sees no such variation.
    lag = u(.025,.125)
    load = x + u(-.65,.65)*y + u(-.55,.55)*z
    displacement = np.interp(t-lag,t,load)
    coherent = u(10,14)*(displacement*(1+u(.12,.28)*drift)+.13*x*y)
    exposure = 1+light*(osc(.31)+.45*osc(1.36)+.25*x)
    video = np.empty((len(t),16,40))
    for side in range(2):
        r,c = np.indices((16,20))
        h = r-u(6.6,8.6)-tilt*u(-2,2)*(c-10)/10
        w = c-u(8,11)
        trim = (c==0)|(c==19)
        eye = ((h/u(3,4.4))**2+(w/8)**2<1)
        skin = ~(eye|trim)
        dc = np.where(trim,2600,np.where(eye,930,2150)+14*h+8*w)+rng.normal(0,55,r.shape)
        def field(a,b):
            return a[:,None,None]*b
        raw = dc-field(pulse(p+(2*side-1)*.008),skin*u(15,19)*(1+.1*np.sin(c*.35)+.06*h/8))
        raw += field(delay+.35*drift*y,(~trim)*(w/3+2*side-1))
        raw += field(y+.23*x*z,(~trim)*h*.52)+field(z,skin*rng.normal(0,2,h.shape))
        raw += field(coherent,skin*(1+.12*h/8+.08*w/10)*u(.9,1.1))
        blink = sum(np.exp(-((t-k)/.093)**2) for k in u(1,59,int(10*lid)))
        gaze = np.tanh(5*osc(.091))
        raw += field(blink,eye*750)+field(gaze,eye*w*24)
        raw += field(np.maximum(0,osc(.37))**6,(~trim)*np.exp(-((w-4)**2+h*h)/3)*(3500 if name=='glare' else 880))
        video[:,:,20*side:20*(side+1)] = field(exposure,raw)
    video += rng.standard_normal(video.shape)*(3*noise)*np.sqrt(video.clip(1)/2000)
    return video.round().clip(0,4095).astype('uint16'),imu,fs,pulse(p),rates
