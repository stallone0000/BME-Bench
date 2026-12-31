"""Manufactured incompressible flows in a curved variable-section tube."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# narrowing, bend, skew, vortex, noise, VENC, anchor density, void, contamination, bias, blur
profiles = [
 (.13,.13,.21,.09,.027,.49,.24,1,.04,.04,.10),
 (.29,.09,.16,.07,.030,.45,.19,2,.05,.05,.12),
 (.12,.24,.23,.10,.029,.53,.20,2,.04,.06,.15),
 (.16,.12,.19,.18,.032,.46,.21,1,.06,.04,.12),
 (.17,.14,.29,.08,.026,.46,.18,2,.05,.05,.16),
 (.12,.13,.21,.10,.047,.51,.26,1,.05,.04,.15),
 (.19,.11,.19,.09,.032,.32,.18,1,.04,.05,.11),
 (.15,.16,.22,.10,.029,.54,.11,3,.04,.05,.14),
 (.13,.12,.23,.12,.031,.49,.20,2,.13,.04,.11),
 (.18,.16,.21,.09,.032,.48,.21,2,.06,.11,.13),
 (.20,.13,.19,.11,.031,.47,.20,1,.04,.05,.38),
 (.24,.19,.23,.14,.036,.39,.16,3,.08,.08,.24)]
K = 25
def make(row, rep, seed):
    rng = np.random.default_rng([seed, row, rep])
    sten,bend,skew,spin,noise,venc,density,void,outlier,bias,blur = profiles[row]
    pi = np.pi
    rot = Rotation.random(random_state=rng).as_matrix()
    center = rng.uniform(-.08,.08,3)
    r0 = .0032*(1+.06*np.cos(2*pi*rep/8))
    z = np.linspace(-.012,.012,K)
    phase = rng.uniform(-pi,pi,8)
    t = z/.012
    k = 1.8*pi
    wave = k*t + phase[0]
    h = (t-.25*np.sin(phase[1]))/.36
    scale = 1-sten*np.exp(-h*h)+.05*np.sin(wave)
    ds = (2*sten*h*np.exp(-h*h)/.36+.05*k*np.cos(wave))/.012
    radii = r0*scale
    shift = np.stack([.012*bend*np.sin(3*t+phase[2])/3,
                      -.012*bend*np.cos(4*t+phase[2])/4,z],1)
    slope = np.stack([bend*np.cos(3*t+phase[2]),bend*np.sin(4*t+phase[2])],1)
    nodes,weights = np.polynomial.legendre.leggauss(5)
    a = 14
    rr = np.sqrt(np.r_[(nodes+1)/2,1.])
    rad = np.tile(np.repeat(rr,a),K)
    ang = (np.arange(len(rad))%a+rng.uniform(size=K*len(rr)).repeat(a))*2*pi/a
    x,y = rad*np.cos(ang),rad*np.sin(ang)
    i = np.repeat(np.arange(K),a*len(rr))
    wall = rad==1
    uv = np.stack((x,y),1)
    local = shift[i].copy()
    local[:,:2] += uv*radii[i,None]
    s = slope[i] + r0*ds[i,None]*uv
    normal = np.c_[uv,-(uv*s).sum(1)]
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    normal[~wall] = 0
    area = pi*radii[i]**2*np.tile(np.repeat(np.r_[weights/2,0.]/a,a),K)
    # In the unit disk use div_xy F for axial redistribution,
    # -R d_z F for compensating cross-flow and a stream function for swirl.
    b = 1-rad**2
    mean = .36+.035*np.sin(2*pi*rep/8)
    w = 2*b*(1+(.35+.22*np.cos(phase[3]))*(rad**2-1/3))
    v = np.zeros_like(uv)
    for j,(amp,freq,width) in enumerate([(1,2.3,0),(.55,4.7,1.35),(.36,6.5,2.4)]):
        phi = phase[j+3]
        e = np.array([np.cos(phi),np.sin(phi)])
        delta = uv - .53*np.roll(e,1)
        g = np.exp(-width*(delta**2).sum(1))
        pot = b*b*g
        grad = -4*(b*g)[:,None]*uv-2*width*pot[:,None]*delta
        osc = freq*t[i]+phase[j+5]
        w += skew*amp*(grad@e)*np.cos(osc)
        v += (skew*amp*r0/.012*freq*pot*np.sin(osc))[:,None]*e
        v += (spin*amp*np.sin(osc+.7))[:,None]*np.c_[grad[:,1],-grad[:,0]]
    axial = w*mean/scale[i]**2
    axial *= (mean*pi*r0**2 / np.bincount(i,area*axial))[i]
    field = np.c_[s*axial[:,None]+v*mean/scale[i,None],axial]@rot.T
    field[wall] = 0
    pos = local@rot.T+center
    # Static tissue samples and residual low-order scanner phase.
    cal = rng.uniform([- .007,-.007,-.012],[.007,.007,.012],(280,3))
    cal = cal[np.linalg.norm(cal[:,:2],axis=1)>.0049]@rot.T+center
    coeff = rng.normal(size=(10,3))*bias
    coeff[4:] *= .32
    def offset(p):
        X = (p-center)/.012
        return np.c_[np.ones(len(p)),X,(X[:,:,None]*X[:,None,:])[:,*np.triu_indices(3)]]@coeff
    def corrupt(shape,std,rate):
        return rng.normal(size=shape)*std + (rng.random(shape[:-1]+(1,))<rate)*rng.normal(size=shape)*.38
    static = offset(cal)+corrupt(cal.shape,noise*.6,outlier)
    gain = 1-blur*rad**4
    sigma = noise*(1+.6*rad**3)*rng.uniform(.8,1.2,len(rad))
    raw = (gain[:,None]*field+offset(pos))[:,None,:]+corrupt((len(i),2,3),sigma[:,None,None]*np.array([[1.],[2.1]]),outlier)
    raw[:,0] = (raw[:,0]+venc)%(2*venc)-venc
    keep = rng.random((len(i),2)) < [.86,density]
    start = rng.integers(4,K-void-3)
    keep[(i>=start)&(i<start+void)&(uv@np.array([np.cos(phase[0]),np.sin(phase[0])])>-.3),:] = False
    keep[wall] = False
    raw[~keep] = np.nan
    p = rng.permutation(len(pos))
    pos = pos[p]
    idx = cKDTree(pos).query(pos,14)[1][:,1:]
    edges = np.vstack((np.arange(len(pos)).repeat(13),idx.ravel()))
    return SimpleNamespace(pos=pos, edge_index=edges, wall=wall[p],normal=normal[p]@rot.T,
        section=i[p], area=area[p], axes=rot, uv=uv[p], radius=radii, slope=s[p],
        z=z, flux=mean*pi*r0**2, measure=raw[p], sigma=sigma[p], gain=gain[p],
        venc=venc, static_pos=cal, static=static),field[p]
