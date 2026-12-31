"""Paired scalp/vascular phantom, TR one second."""
import numpy as np
import torch
from scipy.signal import lfilter
from scipy.ndimage import gaussian_filter1d

# peak, log-gain jitter, background, ocular, pulse, contact, dropout,
# mains, beta intrusion, neural time scale, task level, undershoot
REGIMES = {
    "rest_drift": (5.5,.065,1.55,33,13,.10,.06,12,14,4,0,.18),
    "pulse_train": (4.4,.037,1.6,12,43,.12,.05,9,22,3,.3,.14),
    "frontal": (6,.045,1.7,95,16,.10,.08,7,14,2.8,.4,.21),
    "lead_loss": (5,.048,1.5,22,11,.19,.38,7,16,3,.2,.15),
    "cable_motion": (5.2,.095,1.6,32,20,.25,.1,14,30,3.4,.3,.16),
    "fast_response": (3.8,.04,2,16,12,.12,.08,13,21,1.95,.55,.16),
    "delayed": (7,.048,1.9,24,17,.15,.14,11,11,4,.5,.20),
    "low_snr": (5.7,.04,3.1,33,14,.12,.07,16,13,2.8,.1,.13),
    "rebound": (4.9,.055,1.8,29,20,.14,.10,16,17,3,.5,.32),
    "myogenic": (5.6,.052,1.6,27,12,.31,.09,8,48,2.6,.55,.14),
    "line_surge": (5.1,.05,1.8,34,19,.12,.09,49,18,3.7,.35,.2),
    "mixed_task": (6.1,.07,2.2,47,25,.21,.20,21,30,2.1,.65,.24),
}


def subject(rng, regime, decoder, frames=420):
    peak,jitter,bg,eye,pulse,contact,drop,line,emg,tau,task,dip = REGIMES[regime]
    z = rng.standard_normal
    # Distributed equivalent scalp fields with smooth spatial harmonics.
    ang = np.arange(26)*2*np.pi/26
    h = np.arange(1, 11)
    basis = np.column_stack((np.cos(ang[:,None]*h), np.sin(ang[:,None]*h)))
    lead = (basis / np.tile(h**.53, 2)) @ z((20,8))
    lead += .65*z((26,8))
    lead /= lead.std(0)
    nuisance = np.column_stack((np.ones(26), np.exp(2*np.cos(ang))/4,
                                np.sin(ang+.6)+.5*np.cos(3*ang)))
    lag = np.arange(15.5,0,-1)[:,None]
    delay = peak + rng.uniform(-.8,.8,8)
    width = rng.uniform(1.25,2.2,8)
    def kernel(p,w):
        k = np.exp((p/w)**2*(np.log(lag/p)-lag/p+1))
        return k/k.sum(0)
    filt = kernel(delay,width)-dip*kernel(delay+5,2.5)
    gain = rng.uniform(.74,1.36,(2,8))
    beta_center = rng.uniform(18,22,8)
    alpha_center = rng.uniform(9.5,11)
    sensitivity = rng.uniform(.85,1.15,(2,8))

    def scan(n, transfer):
        n += 15
        t = np.arange(200)/200
        time = np.arange(n)[:,None]+t
        def slow(k, scale):
            return lfilter([np.sqrt(1-np.exp(-2/scale))],[1,-np.exp(-1/scale)],
                           z((n+30,k)),axis=0)[30:]
        def interp(x):
            return x[:,None,:] + (np.roll(x,-1,0)-x)[:,None,:]*t[None,:,None]
        def smooth(k,scale):
            data = slow(k,scale)
            return interp(np.vstack([data, data[-1:]]))[:-1]
        # Two partly shared amplitude processes and intermittent task blocks.
        groups = np.arange(8)%3
        block = (np.sin(time*.21) > .25)[...,None] * task * transfer
        drive = .73*smooth(8,tau)+.61*smooth(3,2*tau)[:,:,groups]
        drive += block*np.cos(np.arange(8))
        na = np.clip(-.31*drive+.21*smooth(8,tau),-1.15,1.15)
        nb = np.clip(.33*drive+.22*smooth(8,tau),-1.15,1.15)
        # Phase diffusion about a common alpha clock, beta clocks vary by source.
        common = time*alpha_center + .17*smooth(1,4)[:,:,0]
        phi = 2*np.pi*common[:,:,None] + 1.55*smooth(8,tau) + rng.uniform(-3,3,8)
        theta = 2*np.pi*time[:,:,None]*beta_center + 2*smooth(8,2)
        alpha = 4*sensitivity[0]*np.exp(na)*np.cos(phi)
        beta = 3*sensitivity[1]*np.exp(nb)*np.cos(theta)
        src = alpha+beta
        # Signed local phase coordination and log envelope contrast.
        pair = np.cos(phi-np.roll(phi,-1,axis=2)).mean(1)
        neural = np.stack([1.65*pair, (nb-na).mean(1)*1.55],axis=1)
        views = np.einsum('nbsl,ls->nbs',np.lib.stride_tricks.sliding_window_view(
            neural,16,axis=0),filt)*gain
        pred = decoder(*torch.tensor(views.transpose(1,0,2),dtype=torch.float32)).numpy()
        bold = pred + .049*slow(32,2.6)[15:] + .018*slow(1,4)[15:]
        # Mobile scalp montage with moving impedances, pulse and reference pickup.
        intensity = 1 if transfer else .54
        imp = np.exp(jitter*intensity*slow(26,10))
        ecg = (time*rng.uniform(.93,1.36)+.045*slow(1,4))%1
        cardiac = pulse*(np.exp(-((ecg-.4)/.037)**2)-.42*np.exp(-((ecg-.51)/.09)**2))
        blink = eye*np.maximum(0,slow(1,1)-.65)*np.exp(-((t-.35)/.11)**2)
        hum = line*np.sin(2*np.pi*time*rng.choice([50.,60.]))*(1+.3*slow(1,6))
        fields = np.stack([hum,blink,cardiac],2)*intensity
        # Rhythmic movement in the reference and a spatially diffuse jaw tremor.
        fields[:,:,0] += intensity*9*slow(1,4)*np.sin(time*2*np.pi*10.4)
        fields[:,:,1] += intensity*10*slow(1,3)*np.cos(time*2*np.pi*20.2)
        x = (src @ (lead + intensity*.043*z(lead.shape)).T + fields @ nuisance.T)*imp[:,None,:]
        x += bg*(.8 if not transfer else 1)*z(x.shape)
        x += .65*gaussian_filter1d(z(x.shape),3,axis=1)*3
        for i in range(n):
            bad = rng.choice(26,6,replace=False)
            for j in bad[:rng.binomial(4,min(.95,(.51+contact)*intensity))]:
                f = rng.uniform(9,12) if rng.random()<.5 else rng.uniform(17,23)
                x[i,:,j] += 1.55*emg*(.38*z(200)+np.sin(2*np.pi*t*f))
            if rng.random()<drop*intensity:
                x[i,:,bad[-2:]] = 0
        return x.transpose(0,2,1),bold

    cal,y = scan(360,False)
    test,ref = scan(frames,True)
    return tuple(np.ascontiguousarray(v,np.float32) for v in (cal,y,test,lead,nuisance,ref))
