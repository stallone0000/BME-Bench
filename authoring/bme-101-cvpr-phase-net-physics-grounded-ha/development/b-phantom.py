import numpy as np

# Dominant optical mode, noise, clock centre, excursion, longest gap, dropout
REGIMES = {
    'diffuse':    (1.2,.55,.45,.24,1.29,.083,13,6),
    'chromatic':  (.45,1.4,.45,.26,1.54,.10,14,8),
    'glints':     (.58,.65,1.6,.23,1.68,.108,16,10),
    'shadow':     (1.35,.6,.8,.24,1.43,.091,15,16),
    'dim':        (.65,.65,.5,.39,1.59,.079,12,6),
    'occlusion':  (.65,.7,.6,.25,1.39,.095,14,32),
    'slow':       (.76,.7,.5,.23,1.02,.078,15,8),
    'rapid':      (.63,.9,.6,.26,2.18,.11,14,9),
    'accel':      (.7,.85,.55,.24,1.63,.174,12,7),
    'resonance':  (.87,.95,.55,.24,1.46,.086,16,8),
    'long_loss':  (.68,.66,.5,.21,1.37,.059,30,5),
    'mixed':      (.93,.94,.85,.29,1.79,.114,17,14),
}

def stream(name, rep):
    m,c,h,s,f,d,g,k = REGIMES[name]
    rng = np.random.default_rng([714392, list(REGIMES).index(name), rep])
    u = rng.uniform
    t = np.arange(840)[:,None]/30
    y,x = np.indices((8,8)).reshape(2,-1)/7
    tau = 2*np.pi
    def wave(rate,offset=0):
        return np.sin(tau*(t*rate+offset)+u(0,tau))
    freq = f+u(-.04,.04)+d*(.78*wave(u(.043,.079))+.31*wave(.123))
    phase = tau*np.cumsum(freq,axis=0)/30+u(0,tau)
    z = (1+.089*wave(.096))*np.sin(phase)+u(.115,.185)*np.sin(2*phase+u(-1,1))+.043*np.sin(3*phase+.35)
    bpm = np.convolve(freq.ravel(),np.ones(30)*2)[:840]
    # Two independently moving fields plus intermittent reflections
    motion = wave(f+.025 if name=='resonance' else u(.32,1.15),.75*x+.36*y+.1*wave(.21))
    tint = wave(u(.85,1.95),.75*y-.42*x+.12*wave(.13))
    shadow = np.tanh(4*(x-.5+.46*wave(.22)))
    flash = np.exp(-((x-.5-.45*wave(.31))**2+(y-.5-.42*wave(.43))**2)/.045)
    broad = m*(motion+.53*shadow)+2.1*h*flash
    color = c*(tint+.27*wave(.29,x))-.87*h*flash
    sensitivity = u(.35,1.38,64)
    a = sensitivity*(u(.38,.72,64)*broad+u(-.78,.78,64)*color)+.056*wave(1.18,x-y)
    sigma = np.clip(s*u(.59,1.5,64)*(1+.17*wave(.12,x)),.1,1.6)
    sigma[:,0],sigma[:,-1] = .1,1.6
    gain = u(.002,.008,64)
    gain[1:3] = [.002,.008]
    pulse = z+a+sigma*rng.standard_normal(a.shape)
    red,blue = .032*broad+.019*color,.032*broad-.019*color
    depth = np.stack([red,.032*broad+gain*pulse,blue],axis=-1)
    dc = u(.29,.91,(64,3))*(1+.23*wave(.17)[:,:,None])*(1+.095*wave(.27,np.arange(3)/3)[:,None,:])
    rgb = dc*np.exp(-depth)
    mask = np.argsort(np.argsort(wave(.18,x*.71+y*.33)+u(-.25,.25,a.shape),axis=1),axis=1)<k
    for start,length in zip([192,388,596,763],[g,9,round(.8*g),11]):
        j = start+rng.integers(-23,24)
        mask[j:j+length] = True
    rgb[mask] = 0
    frames = np.concatenate((rgb,dc,np.broadcast_to(gain,a.shape)[...,None],sigma[...,None]),axis=-1)
    assert np.all((freq>=.75)&(freq<=2.5))
    return frames.reshape(840,8,8,8),a,z.ravel(),bpm
