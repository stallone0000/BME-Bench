"""Synthetic camera on a tracked facial grid with two neutral strips."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# base bpm, excursions, breathing bpm modulation, pulse, photon noise,
# WB, moving chroma, occlusion, secular gain change, flicker offset (Hz)
PROFILES = [
 (68,  8, 4, 4.4, 2.7,  7, 15, 3, .12, -.16),  # dim desk
 (89, 14, 4, 4.9, 2.1, 10, 18, 4, .13,  .06),  # crossing LED
 (109,18, 6, 5.4, 2.5,  6, 23, 4, .11, -.33),  # recovery
 (120,11, 5, 4.8, 2.3,  7, 17, 6, .14, -.62),  # partial cover
 (78, 10, 6, 3.3, 2.5,  5, 12, 3, .10,  .33),  # low perfusion
 (94, 14, 5, 5.2, 2.6,  8, 26, 5, .12,  .49),  # vigorous nod
 (74,  9, 3, 4.9, 2.3, 11, 14, 4, .16,  .71),  # WB cycling
 (104,11, 4, 5.2, 2.1,  9, 21, 5, .17, -.08),  # automatic gain
 (65,  7, 5, 4.6, 2.1,  8, 20, 4, .11, 1.02),  # near harmonic
 (115,15, 5, 5.3, 3.0,  6, 19, 4, .11, -.25),  # high ISO
 (84, 12, 6, 4.6, 2.2,  7, 16, 7, .12,  .18),  # speech
 (100,18, 4, 5.0, 2.6,  8, 18, 4, .13, -.47),  # repeated rises
]
T = 720

def sample(k, seed, rep):
    rng = np.random.default_rng([seed, k, rep])
    u, n = rng.uniform, rng.standard_normal
    bpm,exc,rsa,amp,noise,wb,motion,count,drift,offset = PROFILES[k]
    t = np.arange(T)/30
    def osc(f):
        return np.sin(2*np.pi*f*t + u(-np.pi,np.pi))
    def colored(s, cols=1):
        a = gaussian_filter1d(n((T,cols)), s, axis=0)
        return a/a.std(0)
    resp = osc(u(.18,.34))
    rate = (bpm + u(-3,3) + exc*np.tanh(1.4*osc(u(.045,.097)))
            + rsa*resp + 1.3*colored(6)[:,0])
    rate = np.clip(rate,47,148)
    phase = u(-np.pi,np.pi) + 2*np.pi/1800*(np.cumsum(rate)-.5*rate)
    env = (1+u(.12,.26)*osc(u(.08,.16))+.12*resp+.05*colored(11)[:,0])
    pulse = env*(np.cos(phase)+u(.22,.39)*(1+.16*resp)*np.cos(2*phase+u(-1.2,.4))
                 +u(.07,.16)*np.cos(3*phase+u(-1.6,.6)))
    # Optical depth in milli-nepers. The central 4x4 tiles are skin.
    skin = np.s_[4:20]
    dc = u(.25,.6,(24,1))*np.ones((1,3))
    dc[skin] *= np.array([1.13,.79,.63])*u(.91,1.09,(16,3))
    lamp = wb*(osc(bpm/60+offset+u(-.045,.045))+.48*colored(2.1)[:,0]
               +.4*osc(.19)+.23*n(T))
    tint = 10*colored(3)
    shade = 28*colored(5)
    field = np.linspace(-1,1,6).repeat(4)
    light = lamp[:,None]*(1+.10*field[None,:]+.04*n((1,24)))
    light[:,skin] *= u(.87,1.13)+drift*osc(u(.04,.1))[:,None]
    x = np.empty((T,24,3))
    x[:] = shade[:,:,None] + tint[:,:,None]*[1,0,-1]
    x += light[:,:,None]*[.1,1,.1]
    # Gloss and tracking displacements excite a second, changing colour direction.
    wobble = (osc(bpm/60+u(-.36,.36))+.69*colored(2.2)[:,0]+.52*osc(.28))
    move = motion*(wobble[:,None]*u(.63,1.37,(1,16))+.42*colored(2,16))
    slope = u(-.45,.45,(1,16)) + drift*osc(u(.05,.16))[:,None]
    x[:,skin] += (1.4*move[:,:,None]+np.stack([move,move*slope,-move],2))
    x[:,skin,1] += u(-.004,.004)*move**2
    perfusion = amp*u(.61,1.39,(1,16))
    colour = np.column_stack([u(.12,.32,16),np.ones(16),u(.12,.32,16)])
    x[:,skin] += (pulse[:,None]*perfusion)[:,:,None]*colour
    for _ in range(count):
        start = rng.integers(30,T-80)
        zone = rng.choice(np.arange(4,20),size=rng.integers(1,5),replace=False)
        length = rng.integers(13,78)
        burst = np.hanning(length)[:,None]*(n((1,3))*32+n((length,3))*12)
        x[start:start+length,zone,:] += burst[:,None,:]
    rgb = dc*np.exp(-x*.001)
    rgb += noise*.001*np.sqrt(.4*rgb)*n(rgb.shape)
    rgb = np.rint(np.clip(rgb,.035,.99)*16383)/16383
    return rgb.reshape(T,6,4,3), pulse, rate
