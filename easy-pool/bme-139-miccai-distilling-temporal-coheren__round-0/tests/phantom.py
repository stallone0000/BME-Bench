"""Independent material-coordinate pulse-echo sweeps."""
import numpy as np
from multiplicative import REGIMES, sweep_pair
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import expit

names = ('lateral','axial','torsion','compression','flexure','decorrelation',
         'shadow','gain','weak_capsule','double_echo','lobulated','drift', *REGIMES)
y,x = np.indices((80,96),dtype=float)
x -= 47.5
y -= 39.5

CASES_PER_REGIME = 8

def case(i):
    kind = names[i//CASES_PER_REGIME]
    if kind in REGIMES:
        return sweep_pair(651780022,kind,i%CASES_PER_REGIME)
    r = np.random.default_rng(90825118 + 107*i)
    mix = np.linalg.qr(r.normal(size=(12,12)))[0]
    coeff = r.normal(size=12)
    coeff[:6] *= .63 / np.linalg.norm(coeff[:6])
    coeff[6:] *= (.80 if kind=='drift' else .55)/np.linalg.norm(coeff[6:])

    def sweep(n):
        a,b = r.uniform(23,28),r.uniform(17,21)
        cx,cy = r.uniform(-3,3,2)
        phases = r.uniform(-np.pi,np.pi,14)
        def field(s):
            f = gaussian_filter(r.normal(size=(144,160)),s)
            return f/f.std()
        scatter = [field(1.23) for _ in range(2)]
        rows,flows = [],[]
        prev = None
        for j in range(n):
            h,k,m,d,e,f = np.sin(phases[:6]+j*np.array([.83,.71,.64,.91,.74,.69]))
            tx,ty = h*(6 if kind=='lateral' else 3), k*(5 if kind=='axial' else 2.3)
            theta = (.105 if kind=='torsion' else .045)*m
            c,s = np.cos(theta),np.sin(theta)
            sx = 1+.028*d
            sy = 1-(.092 if kind=='compression' else .037)*d
            bend = (.0022 if kind=='flexure' else .00085)*e
            u = (c*(x-tx)+s*(y-ty))/sx
            v = (-s*(x-tx)+c*(y-ty))/sy - bend*u*u
            if prev is not None:
                X,Y,C,S,A,B,D = prev
                px,py = A*u,B*(v+D*u*u)
                flows.append([x-X-C*px+S*py,y-Y-S*px-C*py])
            prev = tx,ty,c,s,sx,sy,bend
            U,V = (u-cx)/a,(v-cy)/b
            phi = np.arctan2(V,U)
            rad = 1+.055*np.cos(2*phi+phases[6])+.044*np.sin(3*phi+phases[7])
            rad += (.077 if kind=='lobulated' else .019)*np.cos(5*phi+phases[8])
            z = (rad-np.hypot(U,V))*np.sqrt(a*b)
            q = .155 if kind=='decorrelation' else .052
            amp = np.hypot(*(map_coordinates(t,[v+72,u+80],mode='reflect')+
                             q*field(1.2)[32:112,32:128] for t in scatter))
            capsule = (.16 if kind=='weak_capsule' else .33)*np.exp(-.5*(z/.86)**2)
            ghost = (.43 if kind=='double_echo' else .14)*expit(u/5)*np.exp(-.5*((z+4.6)/.92)**2)
            gain = (1+(.21 if kind=='gain' else .07)*f)*np.exp(-.0027*y)
            gain *= 1-(.54 if kind=='shadow' else .16)*np.exp(-.5*((x-12*h)/6)**2)*expit((y+6)/6)
            img = gain*((.49-.14*expit(z))*np.log1p(amp)+capsule+ghost)
            img = np.clip(img+r.normal(0,.009,x.shape),0,1)
            base = np.stack([np.ones_like(x),np.sin(u/16),np.sin(v/13),np.cos((u+v)/14),
                np.sin((u-v)/11),np.cos(u/10-v/16),h+0*x,k+0*x,m*np.sin(x/13),
                d*np.cos(y/14),e*np.cos((x-y)/19),np.sin(x/16+y/11+phases[9]+j*.81)])
            common = z + np.einsum('c,chw->hw',coeff,base) + .055*field(4)[32:112,32:128]
            views = [common+.065*field(3)[32:112,32:128] for _ in range(2)]
            feat = np.einsum('ij,jhw->ihw',mix,base)+r.normal(0,.014,base.shape)
            rows.append((img,*views,feat,z))
        return tuple(np.array(col,dtype='f') for col in zip(*rows))+(np.array(flows,dtype='f'),)
    return sweep(10),sweep(8)
