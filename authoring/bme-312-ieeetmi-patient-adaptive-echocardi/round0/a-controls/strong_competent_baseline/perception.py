"""Multiscale robust polynomial tracking with photometric correction."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import CubicSpline


class Perception:
    def __init__(self,calibration):
        self.ref = calibration
        self.rows, self.cols = np.indices(calibration.shape)
        a = np.linspace(-1,1,96)
        f = np.polynomial.legendre.legvander(a,4)
        modes = [(i,j) for i in range(5) for j in range(5-i)]
        self.basis = np.stack([np.outer(f[:,i],f[:,j]) for i,j in modes],-1)
        w = np.array([(i+j+1)**3 for i,j in modes])
        self.penalty = np.r_[.00025*w,.00025*w,.36*w]
        self.state = np.zeros(len(self.penalty))
        self.speed = self.state.copy()
        self.pyramid = []
        for s in (1.1,.45,0):
            frame = gaussian_filter(calibration,(s,0))
            self.pyramid.append((s,frame,*np.gradient(frame)))

    def posterior_sample(self, measurements, mask, previous, seed):
        lines = np.flatnonzero(mask[0,:,-1])
        y = measurements[:,lines,-1]
        b = self.basis[:,lines].reshape(y.size,-1)
        grid = np.stack([self.rows[:,lines].ravel(),self.cols[:,lines].ravel()])
        predicted = self.state + .6*self.speed
        u = predicted.copy()
        for scale,ref,dy,dx in self.pyramid:
            target = gaussian_filter(y,(scale,0)).ravel()
            for k in range(3):
                loc = grid + u[:30].reshape(2,15)@b.T
                z,gy,gx = [map_coordinates(im,loc,order=1,mode='nearest') for im in (ref,dy,dx)]
                err = target-z-b@u[30:]
                J = np.hstack([b*gy[:,None],b*gx[:,None],b])
                weighted = J.T / np.sqrt(1+(err/(.04+.02*scale))**2)
                lhs = weighted@J+np.diag(self.penalty)
                u += .83*np.linalg.solve(lhs,weighted@err+self.penalty*(predicted-u))
        self.speed = .3*self.speed+.7*(u-self.state)
        self.state = u
        dr,dc,gain = np.einsum('yxi,ji->jyx',self.basis,u.reshape(3,15))
        warped = map_coordinates(self.ref,[self.rows+dr,self.cols+dc],order=1,mode='nearest')+gain
        residual = y-warped[:,lines]
        x = np.arange(96)
        correction = CubicSpline(lines,gaussian_filter(residual,(.8,0)),axis=1,bc_type='natural')(x.clip(lines[0],lines[-1]))
        dist = abs(x[:,None]-lines).min(1)
        est = warped + correction*np.exp(-.5*(dist/3)**2)
        gy,gx = np.gradient(est)
        spread = np.sqrt(np.clip(1.8*np.median(abs(residual)),.017,.045)**2 + (.55*gx)**2)
        p = np.array([est+spread,est-spread,est+.45*gy,est-.45*gy]).clip(0,1)
        p[:,:,lines] = y
        past = np.tile(measurements[None,...,:2],(4,1,1,1)) if previous is None else previous[...,1:]
        return np.concatenate((past,p[...,None]),axis=-1)
