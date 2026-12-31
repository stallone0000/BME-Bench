"""Generate the calibration bank and repeated acquisitions in the scoring process."""
import json
from pathlib import Path
import numpy as np

# Distinct shifts in tissue, flow, noise, spatial motion, missing encodes, pulsatility.
# name, sigma, missing, spatial incidence, drift sd, f center, q center, D center, pulse, spikes
REGIMES = [
    ('weak-perfusion', .010,.08,.46,.018,.123,5.2,1.20,.21,.035),
    ('rapid-shunt',    .011,.09,.42,.026,.223,7.8,1.35,.27,.045),
    ('stasis',         .009,.12,.50,.014,.159,2.7,1.08,.22,.036),
    ('dropout',        .010,.27,.42,.020,.183,5.5,1.19,.18,.038),
    ('coil-drift',     .011,.07,.48,.043,.176,5.2,1.33,.19,.045),
    ('motion',         .010,.08,.87,.018,.191,5.1,1.22,.24,.04),
    ('high-diffusion', .010,.13,.49,.024,.205,5.7,1.72,.26,.04),
    ('impulses',       .010,.08,.38,.022,.18,5.5,1.23,.22,.125),
    ('restricted',     .010,.12,.55,.02,.164,4.5,.82,.19,.04),
    ('low-SNR',        .016,.08,.47,.019,.202,5.2,1.29,.24,.036),
    ('pulsatile',      .011,.14,.59,.021,.20,6.1,1.17,.40,.032),
    ('mixed',          .013,.19,.68,.032,.156,6.8,1.38,.31,.07),
]
V,T,N,K = 512,8,15,12
DT,L,S = .0005,201,384

def bank(core, folder, seed):
    rng = np.random.default_rng(seed)
    graphs = json.loads(Path(__file__).with_name('graphs.json').read_text())
    # Last block is withheld from acquisition but is part of calibration.
    low = np.tile([4,10,20,35,60,100], 10)
    high = np.tile([300,500,800,1100,1450], 3)
    b = np.r_[np.zeros(3),low,high]
    m = len(b)
    angles = (np.arange(14)*np.pi*0.61803399)%np.pi
    gradients = []
    for j,bj in enumerate(np.r_[low,np.tile([7,25,55,95],6)]):
        block = j//6
        a = angles[block]
        direction = np.array([np.cos(a),np.sin(a),0.])
        gradients.append(core.getGradPGSE(bj,[.012,.018,.022][block%3],
                       [.03,.05,.07][(block//2)%3],direction,DT,L)[:3])
    G = np.array(gradients)
    np.save(folder/'g.npy',G)
    walks = np.lib.format.open_memmap(folder/'walk.npy', mode='w+', dtype=float,
                                      shape=(N,K,3,L,S))
    props = np.empty((N,K,4))
    ref = np.empty((N,K,len(G)))
    for i,idx in enumerate(rng.permutation(15)[:N]):
        xyz,u,v,radii,src,sink = graphs[idx]
        rad = np.full((len(xyz[0]),)*2,np.nan)
        rad[u,v] = rad[v,u] = radii
        for k,q in enumerate(np.linspace(.00032,.0054,K)):
            net = core.pipenet(np.array(xyz),rad.copy(),q,src,sink)
            walk,visits = net.GetTrajUniformSeed(L,S,DT,rng.integers(2**32))
            walks[i,k] = walk
            props[i,k] = q,*net.calcMicroPar(),visits
            phase = np.einsum('gct,ctw->gw',G,walk,optimize=True)*(-267522187*DT)
            ref[i,k] = np.hypot(np.cos(phase).mean(1),np.sin(phase).mean(1))
            j = (i*K+k)%len(G)
            scalar = core.Traj2Signal(walk,*G[j],DT)[0]
            assert abs(ref[i,k,j]-scalar) < 1e-10
    np.save(folder/'p.npy',props)
    np.save(folder/'b.npy',b)
    return b,ref,props

def sample(regime,seed,b,ref):
    name,sigma,miss,motion,drift,f0,q0,d0,pulse,spikes = regime
    rng = np.random.default_rng(seed)
    m = len(b)
    x = np.linspace(-1,1,V)
    f = np.clip(f0+rng.uniform(-.067,.067,V),.065,.31)
    d = d0+rng.uniform(-.30,.30,V)
    a = 2*np.pi*np.arange(T)/T + rng.uniform(0,2*np.pi,(V,1))
    base = q0+rng.uniform(-2.4,2.4,(V,1))
    q = base*(1+pulse*rng.uniform(.4,1.3,(V,1))*np.sin(a)
              +.05*np.cos(2*a+rng.normal(size=(V,1)))) + rng.normal(0,.09,(V,T))
    q = np.clip(q,0,K-1)
    lo = np.minimum(q.astype(int),K-2)
    net = rng.integers(N,size=(V,1))
    w = np.zeros((V,T,N,K))
    ix = np.arange(V)[:,None],np.arange(T),net
    w[ix+(lo,)] = 1-(q-lo)
    w[ix+(lo+1,)] = q-lo
    vascular = np.zeros((V,T,m))
    vascular[:,:,b==0] = 1
    vascular[:,:,(b>0)&(b<=100)] = (w.reshape(V,T,-1) @ ref[:,:,:60].reshape(-1,60))
    clean = (1-f[:,None,None])*np.exp(-d[:,None,None]*b/1000)+f[:,None,None]*vascular
    # Temporal flat-field calibration fixes the global bias of the smooth component.
    coeff = rng.normal(0,drift,(2,T,m))
    coeff -= coeff.mean(1,keepdims=True)
    gain = 1 + coeff[0] + x[:,None,None]*coeff[1]
    left = rng.integers(0,int(.70*V),(T,m))
    length = rng.integers(int(.09*V),int(.30*V),(T,m))
    amp = rng.uniform(.032,.125,(T,m))*rng.choice([-1,1],(T,m))
    amp *= rng.random((T,m))<motion
    gain += amp*((np.arange(V)[:,None,None]>=left)&(np.arange(V)[:,None,None]<left+length))
    y = clean*gain+rng.normal(0,sigma,gain.shape)
    y += (rng.random(y.shape)<spikes)*rng.normal(0,.135,y.shape)
    y[rng.random(y.shape)<miss] = np.nan
    return (y,x,sigma), (f,d,w,gain)
