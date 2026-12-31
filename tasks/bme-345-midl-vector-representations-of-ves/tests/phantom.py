import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from core import add_octaves

# tip noise, residual noise, log noise, shift, overlap, width, skew, ghost, bend, lesion, short
families = [
 (.33,.29,.080,.75,1.,.75, 8,4,.75,.45,.05),
 (.41,.34,.093,1.1,1.,.85, 6,5,1.4,.35,.04),
 (.36,.32,.088,.75,.6,.85, 6,4,1.1,.50,.12),
 (.34,.24,.085,.90,1.,1.38,7,4,.65,.80,.03),
 (.42,.32,.095,.80,.8,1.35,5,6,.95,.74,.18),
 (.31,.36,.090,1.6,1.,.80, 8,5,1.3,.40,.08),
 (.40,.27,.103,1.2,.9,1.40,6,4,.80,.78,.06),
 (.35,.31,.081,.90,.5,.80, 7,5,.85,.50,.24),
 (.39,.33,.096,1.2,1.,1.33,4,7,1.1,.80,.03),
 (.33,.30,.088,1.1,.7,1.38,5,5,1.4,.75,.12),
 (.38,.32,.091,.86,.6,.90, 6,6,1.3,.50,.10),
 (.41,.36,.102,1.4,.8,1.32,5,6,1.2,.78,.15)]
T = np.linspace(0,1,17)

def unit(x):
    return x / np.linalg.norm(x)


def phantom(g, family):
    noise,bnoise,rnoise,motion,spread,width,skew,ghost,tort,lesion,short = families[family]
    normal,unif = g.normal,g.uniform
    # Subtree with both continuation and side branches. Store node 0 as the ostium.
    root = np.r_[unif(-4,4,3),unif(1.75,2.32)]
    nodes,par,curves = [root],[-1],[None]
    def grow(i,axis,level):
        if level==4 or (level>=2 and g.random()<.17):
            return
        twins = level==1 or (level>1 and g.random()<.73)
        u = unit(np.cross(axis,normal(size=3)))
        theta = unif(.31,.77)*spread
        for sign in ([-1,1] if twins else [1]):
            a = nodes[i]
            d = unit(axis*np.cos(theta)+u*sign*np.sin(theta))
            length = unif(1.6,2.4) if twins and sign==-1 and g.random()<short else unif(6,12)
            b = np.r_[a[:3]+length*d,a[3]*unif(*((.71,.91) if twins else (.88,.98)))]
            curve = a+(b-a)*T[:,None]
            if length>2.5:
                h = unit(np.cross(d,normal(size=3)))
                wave = np.sin(np.pi*T[:,None]*np.arange(1,4))
                curve[:,:3] += (wave*(tort*length*np.array([.093,.035,.013])*unif(-1,1,3))) @ np.array([h,np.cross(d,h),h])
                curve[:,3] *= np.exp(wave@normal(size=3)*.022)
                if g.random()<lesion:
                    m,s = unif(.24,.76),unif(.042,.098)
                    dip = np.exp(-.5*((T-m)/s)**2)
                    dip -= dip[0]*(1-T)+dip[-1]*T
                    curve[:,3] *= np.exp(-unif(.25,.84)*dip)
            nodes.append(b); par.append(i); curves.append(curve)
            grow(len(nodes)-1,d,level+1)
    grow(0,unit(normal(size=3)),0)
    n = len(nodes)
    order = np.r_[0,g.permutation(np.arange(1,n))]
    p = np.r_[-1,np.argsort(order)[np.array(par)[order[1:]]]]
    nodes = np.array(nodes)[order]
    curves = np.array([curves[j] for j in order[1:]])
    degree = np.bincount(p[1:], minlength=n)
    active = np.flatnonzero(degree)
    view = np.arange(5)*np.pi/5 + normal(0,.06,5)
    proj = Rotation.from_euler('yx',np.c_[view,unif(-.48,.48,5)]).as_matrix()[:,:2] @ Rotation.random(random_state=g).as_matrix()
    gain = normal(0,.068,5)
    shift = normal(0,motion,(5,2))
    hint = nodes[:,:3]+normal(0,.72,(n,3))
    hint[0] = root[:3]
    start = np.einsum('vkj,aj->avk',proj,nodes[active,:3])+shift+normal(0,.105,(len(active),5,2))
    start_r = np.log(nodes[active,3,None])+gain+normal(0,.021,start.shape[:2])
    psf = np.array([gaussian_filter1d(np.eye(17),sigma,axis=0,mode='nearest') for sigma in width*unif(.65,1.35,5)])
    shape = (len(active),5,32)
    tips = np.empty(shape+(2,)); top = np.empty(shape+(3,))
    bend = np.empty(shape+(15,2)); logr = np.empty(shape+(17,))
    for row,q in enumerate(active):
        kids = np.flatnonzero(p==q)
        for v in range(5):
            order = g.permutation(32)
            junk = int(g.integers(2,ghost+1))
            split = g.integers(skew,16) if len(kids)==2 else 32-junk
            groups = np.split(order,[split,32-junk])
            for j,slots in zip(g.permutation(kids),groups):
                m = len(slots); c = curves[j-1]
                bad = g.random()<.16
                tip = proj[v]@c[-1,:3]+shift[v]+normal(0,.075+bad*.97,2)
                tips[row,v,slots] = tip+normal(0,noise,(m,2))
                top[row,v,slots] = np.eye(3)[degree[j]] + normal(0,.48,(m,3))
                residual = c[1:-1,:3]-c[0,:3]-(c[-1,:3]-c[0,:3])*T[1:-1,None]
                warp = np.sin(np.pi*T[1:-1,None])*normal(0,.045+bad*.37,2)
                bend[row,v,slots] = residual@proj[v].T + warp + normal(0,bnoise,(m,15,2))
                logr[row,v,slots] = (psf[v]@np.log(c[:,3])+gain[v]+normal(0,.012+bad*.098)
                                      + normal(0,rnoise,(m,17)))
            x = groups[-1]; source = order[0]
            for array,scale in [(tips,4.),(top,.8),(bend,.62),(logr,.15)]:
                a = array[row,v]
                a[x] = a[source] + normal(0,scale,a[source].shape) + normal(0,scale*.17,a[x].shape)
    pos = add_octaves((tips+80)/160,[1,2,4,8,16,32],-1,include_base=False)
    pos += normal(0,.076,pos.shape)
    return dict(root=root,hint=hint,degree=degree,proj=proj,start=start,start_r=start_r,
                psf=psf,pos=pos,top=top,bend=bend,logr=logr),p,curves
