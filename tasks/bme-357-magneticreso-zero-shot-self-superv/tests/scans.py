"""Retrospective multi-receiver acquisitions of branching fluid phantoms."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2, fftshift, ifftshift

# samples, rms noise, excursion, coil localization, phase curvature,
# partition truncation, radius, tissue, readout slope, shot ordering
CONFIG = [
 (148,.006,1.4,1.3, .6, .74,.84,.044,.55,0),
 (133,.008,2.1,1.5, .9, .68,.92,.055,.65,1),
 (155,.011,1.9,1.4, .7, .76,.96,.048,.80,2),
 (163,.006,2.4,1.1,1.2, .73,.81,.060,.45,2),
 (126,.007,1.7,1.7, .9, .62,.87,.038,.85,0),
 (165,.009,2.5,1.6,1.3, .70,.82,.052,.72,1),
 (144,.005,2.2,1.2,1.1, .60,.75,.045,.63,2),
 (156,.010,1.3,1.3, .6, .67,.94,.065,.75,0),
 (129,.006,2.4,1.6,1.2, .79,.74,.038,.55,1),
 (150,.008,1.8,1.1,1.0, .72,.88,.062,.89,0),
 (171,.007,2.0,1.2,1.4, .63,.79,.050,.80,1),
 (139,.008,2.3,1.5, .8, .74,.90,.046,.93,2),
]


def encode(x, s):
    return fftshift(fft2(ifftshift(s*x[:,None], axes=(-2,-1)), norm="ortho"), axes=(-2,-1))


def scan(i, seed):
    n, d, c = 36, 8, 5
    count, noise, excursion, loc, curve, pf, rad, tissue, slope, order = CONFIG[i]
    r = np.random.default_rng([seed, i])
    u = r.uniform
    j, y, z = np.mgrid[:d, :n, :n].astype(float)
    j -= (d-1)/2
    y -= n//2
    z -= n//2
    Y,Z = y/16,z/16
    body = 1/(1+np.exp(13*((Y+.05)**2+(Z-.04)**2-.89)))
    texture = gaussian_filter(r.normal(size=y.shape), (.85,1.6,1.6))
    bg = tissue*body*np.maximum(.15, .67 + 2*texture + .16*np.sin(5*Y+2*Z))
    fluid = np.zeros_like(y)
    # Tube centerlines in the two encoding directions, varying through readout.
    side = r.choice([-1,1])
    yy, zz = y-u(-1,1), side*z-u(-1,1)
    tilt = u(-.23,.23)
    def tube(start, stop, a, b, v, width, peak, bend):
        nonlocal fluid
        dx, dz = b[0]-a[0], b[1]-a[1]
        x0, z0 = yy-a[0]-v[0]*j, zz-a[1]-v[1]*j
        t = np.clip((dx*x0+dz*z0)/(dx*dx+dz*dz),0,1)
        wave = np.sin(t*np.pi)
        dist = (x0-t*dx-bend*wave*dz/12)**2+(z0-t*dz+bend*wave*dx/12)**2
        along = np.maximum(0,np.maximum(start-j,j-stop))
        w = width*(1+.12*np.sin(t*7+tilt*8))
        fluid = np.maximum(fluid, peak*np.exp(-.5*(dist/w**2+along**2/1.65)))
    v = (tilt, slope*u(-.6,.6))
    fork = (-3.,u(-2,2))
    tube(-4,4,fork,(11,2),v,rad*1.12,.89,1.4)
    for sign in [-1,1]:
        end = (-10,sign*u(6,10))
        tube(-3,3,fork,end,v,rad*.81,.85,sign*.98)
        tube(-2,2,(-6,end[1]*.55),(-5,sign*12),v,rad*.66,.62,.35)
    tube(-1,2,(6,1),(5,-13),(slope*.52,v[1]),rad*.71,.63,-1.75)
    tube(-2,3,(1,1),(-1,7),v,rad*.74,.69,.93)
    for a,b,w,h in [(-1,9,3.2,1.75),(9,-8,1.55,2.4),(-10,-4,1.3,1.3)]:
        dist = ((yy-a-j*tilt)/w)**2+((zz-b-.24*j)/h)**2+((j-u(-1,1))/3.4)**2
        fluid = np.maximum(fluid, u(.6,1.)*np.exp(-.48*dist**1.65))
    if i in (1,4,7,10):
        # localized loss of luminal signal
        fluid *= 1-.74*np.exp(-.5*((yy-3.3)**2+((zz-1.)/1.8)**2+(j/1.9)**2))
    if i in (2,5,8,11):
        tube(-2,1,(-4,-3),(-12,1),v,rad*.67,.68,-.94)
    phase = u(-1,1)+u(-.75,.75)*Y+u(-.75,.75)*Z+.065*j
    phase += curve*(.62*Y*Z+.38*np.sin(2.4*Y-1.7*Z+u(-3,3))+.21*Z**2)
    x = ((bg+fluid)*np.exp(1j*phase)).astype('complex64')
    # Smooth, complex, RSS-normalized receive array, locally invariant along readout.
    theta = np.arange(c)[:,None,None]*2*np.pi/c + u(0, 6)
    a,b = np.cos(theta), np.sin(theta)
    maps = np.exp(loc*(a*Y[0]+b*Z[0])+1j*(1.7*(b*Y[0]-a*Z[0])+theta))
    maps /= np.linalg.norm(maps,axis=0)
    s = np.broadcast_to(maps,(d,c,n,n)).astype('complex64')
    k = encode(x,s)
    ky,kz = y[0],z[0]
    center = np.maximum(abs(ky),abs(kz))<=2
    density = (1+(ky**2+kz**2)/31)**(-.86)
    density *= (ky*r.choice([-1,1]) < .23*n) & (kz*r.choice([-1,1]) < (pf-.5)*n)
    density *= np.where((ky%3==0)&(kz%2==0),3.,1.)
    density[center] = 0
    sel = r.choice(n*n, count-center.sum(),replace=False,p=density.ravel()/density.sum())
    shot = np.full((n,n),-1,'int32')
    shot[center] = 0
    if order:
        line = ky if order==1 else kz
        sel = sel[np.argsort(line.ravel()[sel]+r.normal(0,2.3,len(sel)))]
    shot.flat[sel] = np.arange(len(sel))%3+1
    if order:
        grouped = r.random(len(sel)) < .58
        shot.flat[sel[grouped]] = 1+(line.ravel()[sel[grouped]].astype(int)%3)
    p = np.zeros((4,3))
    angle = u(0,2*np.pi,3)
    if i%2:
        angle = u(0,2*np.pi) + np.array([0, .28, np.pi]) + r.normal(0,.13,3)
    length = u(.5,1,3)*excursion
    p[1:] = np.stack([length*np.cos(angle),length*np.sin(angle),u(-.93,.93,3)],1)
    dy,dz,ph = p[shot].transpose(2,0,1)
    ramp = np.exp(1j*(ph-2*np.pi*(dy*ky+dz*kz)/n))
    eps = (r.normal(size=k.shape)+1j*r.normal(size=k.shape))*noise/np.sqrt(2)
    data = ((k*ramp+eps)*(shot>=0)).astype('complex64')
    return (data,s,shot,noise), (x,fluid,p,k)
