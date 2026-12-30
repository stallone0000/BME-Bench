import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from classical import extract

def track(p):
    centers=np.arange(20,141,5)
    result=[]
    for center in centers:
        t=(np.arange(160)-center)/30
        w=np.exp(-.5*(t/.52)**2)
        y=p*w[:,None]
        bpm=40+np.linalg.norm(np.fft.rfft(y,1800,axis=0),axis=1)[40:201].argmax()
        def residual(v):
            theta=(np.pi/30)*(t*v[0]+t**2*v[1]/2+t**3*v[2]/6)
            a=theta[:,None]*np.arange(1,4)
            x=np.c_[np.sin(a),np.cos(a)]*w[:,None]
            return np.r_[(x@np.linalg.lstsq(x,y,rcond=None)[0]-y).ravel(),.00025*v[2]]
        sol=least_squares(residual,[bpm,0.,0.],bounds=([40,-50,-120],[200,50,120]))
        result.append(sol.x[0])
    return CubicSpline(centers,result)(np.arange(20,140)).clip(40,200)
