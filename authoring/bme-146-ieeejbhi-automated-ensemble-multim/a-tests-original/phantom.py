"""Synthetic acquisition and chart uncertainty, no patient data."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from src.panel import Panel, Camera

# focus, ambient, hair load, specular, framing, pigment, chart uncertainty, cohort
STRESS = [
    (.7,.09,1,.14,.07,.8,.26,0),
    (1.5,.05,1,.09,.11,1,.34,1),
    (.4,.14,2,.11,.05,1.25,.45,2),
    (.55,.08,4,.07,.06,1,.30,3),
    (.8,.06,0,.40,.06,1,.40,4),
    (.45,.07,1,.12,.20,1.1,.39,5),
    (1.2,.12,2,.22,.11,.72,.31,1),
    (.68,.08,1,.12,.08,1.35,.50,2),
    (.55,.10,1,.26,.13,.85,.50,3),
    (1.4,.07,3,.10,.10,1.2,.28,4),
    (.65,.16,1,.32,.14,1.3,.32,5),
    (1.1,.13,3,.22,.18,.94,.46,0)
]
# Optical densities of pigment, vascular contrast, scale, border roughness
TISSUE = np.array([[.16,.17,.18,.09],[.22,.32,.03,.13],
                   [.62,.14,.04,.23],[.51,.04,.01,.05],
                   [.19,.32,.18,.16],[.44,.08,.12,.11]])
SYMPTOMS = np.array([[.6,.25,.12,.12,.08,.35],[.5,.55,.2,.3,.6,.65],
                     [.3,.65,.2,.58,.38,.44],[.32,.22,.05,.1,.04,.53],
                     [.55,.6,.46,.4,.57,.82],[.6,.31,.13,.19,.15,.8]])


def grid(size):
    return np.mgrid[:size,:size] * (2/size) - (1-1/size)


def capture(r, s, dx, n, size, paired):
    blur, light, hair, glare, motion, tone, error, _ = STRESS[s]
    m = 1 if paired else n
    def latent():
        return r.standard_normal((m,1,1))
    def noise():
        return r.standard_normal((n,1,1))
    y, x = grid(size)
    phase = latent()*3
    scale = .56*np.exp(.13*latent()+.08*noise())
    u = (x+motion*noise())/scale
    v = (y+motion*noise())/(scale*.88)
    theta = np.arctan2(v,u)
    p, h, flake, jag = (TISSUE[dx].T[:,:,None,None] *
                        np.exp(r.normal(0,.25,(4,m,1,1))))
    edge = 1+jag*(np.cos(3*theta+phase)+.45*np.sin(7*theta-phase))
    radius = np.hypot(u,v)
    lesion = 1/(1+np.exp(np.clip(17*(radius-edge),-60,60)))
    spot = np.exp(-5*((u-.32*np.cos(phase))**2+(v-.37*np.sin(phase))**2))
    field = gaussian_filter(r.normal(size=(m,size,size)), (0,.85,.85))
    mel = p*lesion*(.88+.64*spot+.58*field)
    blood = h*lesion*(1+.32*np.cos(8*radius+phase))
    scatter = flake*lesion*np.maximum(.3+2*field,0)
    density = np.stack((.57*mel+.17*blood, mel+blood, 1.4*mel+.7*blood),1)-scatter[:,None]
    skin = (.57+.08*latent())*tone
    kd = np.array([.72,1.,1.28])[None,:,None,None]
    reflectance = np.exp(-density-kd*skin[:,None])
    for _ in range(hair):
        a = 3*noise()
        line = y*np.sin(a)+x*np.cos(a)+noise()*.58
        reflectance *= (1-r.uniform(.18,.68,(n,1,1))*np.exp(-400*line**2))[:,None]
    lightfield = light*(noise()+x*noise()+y*noise())
    glint = glare*r.random((n,1,1))*np.exp(-12*((x-.45*noise())**2+(y-.45*noise())**2))
    reflectance *= np.exp(lightfield[:,None]+r.normal(0,light*.55,(n,3,1,1)))
    reflectance += glint[:,None]
    for j, ids in enumerate(np.array_split(r.permutation(n), 4)):
        reflectance[ids] = gaussian_filter(reflectance[ids], (0,0,blur*(j+1)/4,blur*(j+1)/4))
    counts = np.rint((reflectance+r.normal(0,.009,reflectance.shape))*255).clip(2,255)
    image = -np.log(counts/255)-kd*skin[:,None]
    chart = np.zeros((n,27))
    chart[:,0] = (np.array([.67,.65,.55,.35,.71,.62])[dx]+.12*latent().ravel()).clip(.18,.94)
    region = r.integers(0,14,m)
    region = np.where(r.random(m)<.45, np.array([2,6,10,9,4,5])[dx],region)
    chart[np.arange(n),1+region] = 1
    truth = r.random((m,6)) < SYMPTOMS[dx]
    reported = np.logical_xor(truth, r.random((n,6))<error*.61)
    unknown = r.random((n,6))<error*.45
    chart[:,15::2] = ~reported & ~unknown
    chart[:,16::2] = reported & ~unknown
    sector = (np.arctan2(y,x)+np.pi)*2/np.pi
    regions = np.where(x*x+y*y<.125,0,np.where(x*x+y*y>.62,5,1+sector.astype(int)))
    return torch.from_numpy(image), torch.from_numpy(chart), regions


def instrument(r, size):
    y,x = grid(size)
    def camera():
        filters = []
        for i in range(16):
            a,b = r.uniform(-.67,.67,2)
            if i < 3:
                a = b = 0
            f = np.exp(-((y-a)**2+(x-b)**2)*(4 if i<3 else r.uniform(6,28)))
            rgb = np.eye(3)[i] if i<3 else r.normal(size=3)
            rgb /= np.linalg.norm(rgb)
            if i>=3 and rgb.sum()<0:
                rgb *= -1
            if i%4 == 3:
                f -= f.mean()
            filters.append(4*rgb[:,None,None]*f/np.abs(f).sum())
        return Camera(torch.from_numpy(np.reshape(filters,(16,-1))),
                      torch.from_numpy(r.uniform(-.65,.25,16)))
    panel = Panel(camera(),camera())
    dx = r.integers(6,size=768)
    im,t,_ = capture(r,0,dx,len(dx),size,False)
    z = panel.fixed(im).hidden_states
    j = panel.joint.imaging_model(im).hidden_states
    for net, data in [(panel.chart.model,t),(panel.photo.model,z),
                      (panel.early.model,torch.cat((t,z),1)),
                      (panel.joint.classifier,torch.cat((j,t),1))]:
        # Frozen random-feature instruments with deterministic readout calibration
        W = net[0].weight
        W.copy_(torch.from_numpy(r.normal(0,.34,tuple(W.shape))))
        net[0].bias.copy_(-.75*(W @ data.mean(0)) + torch.from_numpy(r.normal(0,.21,32)))
        H = net[:2](data).numpy()
        H = np.column_stack((H,np.ones(len(dx))))
        Y = 6*(np.eye(6)[dx]-1/6)
        beta = np.linalg.solve(H.T@H+np.eye(33)*3, H.T@Y)
        net[3].weight.copy_(torch.from_numpy(beta[:-1].T))
        net[3].bias.copy_(torch.from_numpy(beta[-1]))
    return panel


def suite(seed, count=12, patients=12):
    for s in range(count):
        r = np.random.default_rng([seed,s])
        size = (16,18,20)[s%3]
        panel = instrument(r,size)
        labels = r.choice(6,192,p=[.28,.33,.06,.12,.1,.11])
        im,t,_ = capture(r,s,labels,len(labels),size,False)
        val = panel.predict(im,t).numpy()
        for i in range(patients):
            dx = np.array([(i+STRESS[s][-1])%6])
            x,c,regions = capture(r,s,dx,256,size,True)
            mass = r.lognormal(0,.76,len(c))
            yield s,i,panel,val,labels,x,c,regions,mass/mass.sum(),19
