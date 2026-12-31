from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial.distance import cdist

DATA = Path(__file__).parent/'data'
DEV = 1452801
# SNR, burst count, drift, conductivity excursion, regional delay, scale dispersion,
# dilation, focal delay, temporal curvature, residual morphology
PROFILES = [
    (23,  8,.14,.14, 4.0,.19, .10, 3,1.8,.11),
    (16, 12,.12,.15, 3.7,.17,-.12, 3,2.0,.10),
    (21, 35,.10,.14, 4.1,.15, .06, 4,2.1,.11),
    (23, 10,.38,.12, 3.6,.21,-.09, 4,2.4,.12),
    (24, 13,.12,.55, 3.9,.16, .13, 3,1.9,.10),
    (22, 14,.14,.17, 5.3,.17,-.06, 4,1.9,.10),
    (22, 10,.13,.18, 3.6,.29, .08, 4,1.8,.11),
    (24, 12,.15,.22, 3.8,.17,-.16, 5,2.1,.11),
    (21, 11,.15,.19, 3.7,.16, .08,10,1.7,.11),
    (23, 14,.13,.18, 3.6,.17,-.07, 4,4.0,.10),
    (23, 10,.14,.18, 3.7,.18, .10, 4,2.0,.20),
    (18, 26,.25,.36, 4.5,.23,-.11, 6,2.8,.14),
]
N = 10


def load(name):
    return np.load(DATA/(name+'.npy'), allow_pickle=False)


def cases(seed):
    points = load('points')
    dist = cdist(points,points)
    for k, (snr, count, drift, mismatch, delay, gain, scale, focus, bend, morph) in enumerate(PROFILES):
        for j in range(N):
            rng = np.random.default_rng([seed,k,j])
            ref = load(f'beat{(5*k+7*j)%17:02}')
            n,t = ref.shape
            geom = (k+j)%4
            a,b = load(f'op{geom}0'),load(f'op{geom}1')
            A = .25*a+.75*b
            u = np.arange(t)
            q = (u-(t-1)/2)/((t-50)/2)
            def field(width):
                v = np.exp(-.5*(dist/width)**2) @ rng.normal(size=n)
                return ((v-v.mean())/v.std()).clip(-2.3,2.3)[:,None]
            lesion = np.exp(-.5*(dist[:,rng.integers(n)]/11)**2)[:,None]
            lag = delay*field(17)+focus*lesion+rng.uniform(-4,4)
            amp = (rng.uniform(.88,1.12)+gain*field(15)-.22*lesion).clip(.32,1.75)
            bow = bend*field(21)
            phase = (u-(t-1)/2-lag)/(1+scale)+ (t-1)/2
            phase += bow*np.maximum(0,1-q*q)
            sample = lambda f: map_coordinates(f,[np.broadcast_to(np.arange(n)[:,None],phase.shape),phase],
                                                order=3,mode='constant',cval=0.)
            x = amp*sample(ref)
            x += morph*field(10)*sample(gaussian_filter1d(ref,3,axis=1)) * np.sin(q*2.6+rng.uniform(-3,3))
            x[:, :6] = x[:, -6:] = 0
            x -= x.mean(0)
            clean = A@x + mismatch*(.48+.5*np.sin(2*q+rng.uniform(-3,3)))*((a-b)@x)
            std = clean.std()
            y = clean+std*10**(-snr/20)*rng.normal(size=clean.shape)
            y += drift*std*(rng.normal(size=(192,1))+rng.normal(size=(192,1))*q*.45+
                            .26*np.sin(q*rng.uniform(1,3,(192,1))+rng.uniform(-3,3,(192,1))))
            for lead in rng.choice(192,count,replace=False):
                length = int(rng.integers(7,36))
                start = int(rng.integers(12,t-length-10))
                y[lead,start:start+length] += std*rng.choice([-1,1])*rng.uniform(2,7)*np.hanning(length)
            yield k, (A,y,ref,points), x, clean
