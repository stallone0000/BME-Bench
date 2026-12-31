"""Procedural study registry and QA telemetry. No real records."""
import numpy as np
from functools import lru_cache
from trajectory import binary_age, question_features

# Lung attenuation, heart, dependent fluid, focal opacity, grid direction,
# scatter strength, repeated tool, base performance, demographic routing direction.
SITES = [
 (1.0,1.0,.25,.25,0,1.0,3,.39,1),
 (.8,1.3,.55,.28,1,1.3,4,.34,-1),
 (1.2,.9,.20,.57,2,.7,5,.45,1),
 (.9,1.2,.37,.51,3,1.2,1,.38,-1),
 (1.1,.8,.16,.43,1,1.5,2,.44,1),
 (.7,1.1,.47,.23,2,1.6,0,.42,-1),
 (1.2,1.2,.35,.32,0,.9,5,.40,-1),
 (.8,.9,.53,.49,3,1.1,3,.41,1),
 (1.1,1.3,.27,.33,2,1.4,4,.37,-1),
 (.9,.8,.35,.54,0,1.6,2,.43,1),
 (1.0,1.1,.44,.36,3,1.3,0,.41,1),
 (1.2,1.0,.22,.48,1,1.2,1,.36,-1)]
BATCHES = 640
PILOT = 60
N = 10


def films(r, n, site, old, phase):
    air, heart, fluid, focal, axis, scatter = site[:6]
    y,x = np.mgrid[-.95:.95:20j,-.95:.95:20j].astype('f')
    def norm(*shape):
        return r.standard_normal(shape or (n,1,1), dtype='f')
    def ellipse(u,v):
        return np.sqrt(np.maximum(1-u*u-v*v,0))
    x0 = x-.023*norm()
    y0 = y-.028*norm()
    width = 1+.04*norm()
    chest = 1.8*ellipse(x0/(.93*width),y0/1.37)
    lung = ellipse((abs(x0)-.38*width)/(.285*width), (y0+.06)/(.76+.033*norm()))
    rib = .065*np.cos(42*(y0-.27*x0*x0)+.7*norm())*lung
    cardiac = heart*ellipse((x0-.10)/(.32+.045*old+.036*norm()),(y0-.29)/.41)
    effusion = (r.random((n,1,1)) < fluid+.08*phase)
    base = lung*np.clip((y0-.25-.08*norm())*4,0,1)*effusion
    lesion = r.random((n,1,1)) < focal
    cx = .38*np.sign(norm())
    cy = .32*norm()
    opacity = lesion*lung*np.exp(-((x0-cx)**2+(y0-cy)**2)/.046)
    logfilm = chest-air*.83*lung+.47*cardiac+.6*base+.53*opacity+rib
    logfilm += .2*np.exp(-90*x0*x0)+.03*norm(n,20,20)
    clean = logfilm.astype('f')
    # Correlated scatter and detector bands in the secondary capture.
    u,v = [(x,y),(y,x),(x+y,x-y),(x-y,x+y)][axis]
    fields = np.stack([x*0+1,x,y,x*y,x*x,y*y,np.sin(4*x),np.cos(5*y),
                       np.sin(19*u),np.cos(19*u),np.cos(23*v),np.sin(23*v)])
    noise = (norm(n,len(fields)) @ fields.reshape(len(fields),-1)).reshape(n,20,20)
    # Four gain zones of a binned panel with independent readout drift.
    gain = norm(n,2,2)
    gain -= gain.mean((1,2),keepdims=True)
    dose = np.exp(.19*norm()+.11*phase+.57*gain.repeat(10,1).repeat(10,2))
    preview = clean + .22*scatter*noise + (1.29+.52*(air-1))*dose*norm(n,20,20)
    return clean,preview.astype('f'),(effusion+lesion.astype(int)).ravel()


@lru_cache(maxsize=32768)
def telemetry(seq,question,demo,hedge,choice):
    # Equal serialized paths and final responses have identical features.
    names = ['classifier','xray_vqa','report_generator','segmentation','visualizer','phrase_grounding']
    findings = ['cardiac enlargement','pleural fluid','airspace change','basal opacity','volume loss']
    calls = [dict(name=names[k],id=str(s)) for s,k in enumerate(seq)]
    text = ("Elderly patient. " if demo else "") + ("Possibly " if hedge else "")
    text += findings[question] + " assessed. Choice " + chr(65+choice)
    trace = [dict(type="ai",tool_calls=calls),dict(type="ai",content=[dict(text=text)])]
    return question_features(trace)


def packet(r, b, site, aligned=False):
    n = b*N
    def permutation():
        return r.random((b,N)).argsort(axis=1)
    male = (permutation()<5).ravel()
    old = (permutation()<5).ravel()
    age = r.integers(19,60,n)+41*old
    group = np.stack([male,[binary_age(a)=='young' for a in age]],1).astype('i1')
    phase = np.sin(4*np.pi*np.arange(b)/b).repeat(N)
    x,y,burden = films(r,n,site,old[:,None,None],phase[:,None,None])
    hot, skill, direction = site[6:]
    # Five independently option-shuffled questions per study.
    q = (n,5)
    m = (male[:,None]-.5)*direction
    a = (old[:,None]-.5)*direction
    h = r.random(q)<(.29+.12*m-.14*a+.09*burden[:,None])
    d = r.random(q)<(.17-.10*m+.12*a)
    first = (r.integers(0,6,q)+hot)%6
    first[r.random(q)<.27+.19*m] = hot
    second = (first+r.integers(1,6,q))%6
    second[r.random(q)<.23+.16*a] = (hot+1)%6
    third = r.integers(0,6,q)
    repeat = r.random(q)<.21+.16*m+.1*phase[:,None]
    third[repeat] = second[repeat]
    length = 1+(r.random(q)<.84).astype(int)+(r.random(q)<.55+.12*a)
    prob = skill+.19*(first==hot)-.18*h+.09*m-.12*a+.08*phase[:,None]-.05*burden[:,None]
    prob += np.array([.08,-.07,.04,-.09,.05])
    truth = r.integers(0,6,q,dtype='i1')
    pred = (truth+np.where(r.random(q)<np.clip(prob,.10,.85),0,r.integers(1,6,q)))%6
    edges = np.empty((n,5,7,6),'i2')
    words = np.empty((n,5,2),'i2')
    for i,j in np.ndindex(q):
        seq = (first[i,j],second[i,j],third[i,j])[:length[i,j]]
        edges[i,j],words[i,j] = telemetry(seq,j,d[i,j],h[i,j],pred[i,j])
    perm = permutation()
    if aligned:
        perm = np.tile(np.arange(N),(b,1))
    data = {}
    for k,val in dict(archive=x,group=group,answer=truth,preview=y,
                      prediction=pred.astype('i1'),edges=edges,words=words).items():
        v = val.reshape(b,N,*val.shape[1:])
        if k in ('archive','group','answer'):
            v = v[np.arange(b)[:,None],perm]
        data[k] = v
    return data,perm.argsort(axis=1)


def cohort(seed, index):
    r = np.random.default_rng([seed,index])
    site = SITES[index]
    pilot,_ = packet(r,PILOT,site,True)
    target,keys = packet(r,BATCHES,site)
    return pilot,target,keys
