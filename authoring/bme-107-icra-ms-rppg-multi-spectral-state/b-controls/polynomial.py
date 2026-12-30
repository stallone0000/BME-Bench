"""Joint variable projection over all beds with smooth Legendre phase."""
import numpy as np
from scipy.optimize import least_squares
from numpy.polynomial.legendre import legvander,legder,legval

def track(p):
    x=np.linspace(-1,1,len(p))
    t=x*159/60
    peak=np.linalg.norm(np.fft.rfft(p*np.hanning(160)[:,None],3600,axis=0),axis=1)[80:401].argmax()+80
    carrier=np.pi*peak/60*t
    W=np.exp(-.5*((t[:,None]-t)/.23)**2)
    phi=carrier+np.unwrap(np.angle(W@(p.mean(1)*np.exp(-1j*carrier))))
    V=legvander(x,12)
    init=np.linalg.lstsq(V,phi,rcond=None)[0][1:]
    envelope=legvander(x,6)
    penalty=np.geomspace(.00001,.045,12)
    def residual(v):
        angle=(V[:,1:]@v)[:,None]*np.arange(1,4)
        basis=np.c_[np.sin(angle),np.cos(angle)]
        design=(basis[:,:,None]*envelope[:,None,:]).reshape(160,-1)
        # constrain fast variation of complex harmonic coefficients
        design=np.vstack([design,np.diag(np.tile([0,.06,.09,.14,.21,.45,.9],6))])
        data=np.vstack([p,np.zeros((42,4))])
        coeff=np.linalg.lstsq(design,data,rcond=None)[0]
        return np.r_[(design@coeff-data).ravel(),penalty*v]
    v=least_squares(residual,init,method='lm',max_nfev=180).x
    return np.clip(legval(x[20:140],legder(np.r_[0,v]))*60/159*30/np.pi,40,200)
