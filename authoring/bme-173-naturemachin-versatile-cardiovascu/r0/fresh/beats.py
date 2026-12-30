import numpy as np

def beats(rng,n):
    # Independent beat epochs on the trigger clock, correlated morphology & transit
    a,b,c,d,e,f,g,h,i,j = rng.uniform(-1,1,(10,n,1))
    x = np.arange(64)[None,:] - 14 - 2.8*a
    def bump(t,w):
        return np.exp(-0.5*((x-t)/w)**2)
    amp = 1+.23*b+.10*g
    ecg=amp*(1.55*bump(0,.96+.2*f)-.28*bump(-1.9,.7)-.42*bump(2,.95)+(.34+.19*h)*bump(17+2*c,3.8)+.17*bump(-9,1.9))
    onset=5.7 + 1.65*c - 1.2*b+.7*j
    def wave(start, width):
        u=np.maximum((x-start)/width,0)
        return u**2*np.exp(2*(1-u))
    p=wave(onset,5.4+.7*d)+(.30+.12*e)*wave(onset+11+1.8*d,5.1)-.07*bump(onset+11,1.1)
    v=wave(onset+4+1.4*i,7+.9*d)+(.28+.10*e)*wave(onset+16+1.8*d,6.5)
    bp=(75+11*f+5*b+(46+11*b+5*e)*p-95)/32
    ppg=-.65+(.12*f)+v*(1.62+.39*b+.2*e+.14*i)
    return np.stack([ppg,bp,ecg],1).astype('f')
