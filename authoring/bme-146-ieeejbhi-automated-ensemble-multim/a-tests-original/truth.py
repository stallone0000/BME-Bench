"""Independent reverse-mode attribution check and clinical fidelity scoring."""
import numpy as np
from scipy.special import expit
import torch


def verification_attr(panel, weights, image, chart, regions):
    n = len(image)
    D = np.array([-1,1,1,-1,1,-1])/3
    mix = weights[:4] + weights[4]*np.array([.5,.5,0.,0.])
    pixels = image.flatten(1).numpy()
    clinical = chart.numpy()
    result = np.zeros((n,14))
    for branch,(cam,net) in enumerate((
            (None,panel.chart.model), (panel.fixed,panel.photo.model),
            (panel.fixed,panel.early.model),
            (panel.joint.imaging_model,panel.joint.classifier))):
        A = net[0].weight.numpy()
        b = net[0].bias.numpy()
        if branch==2:
            A = np.roll(A,-27,axis=1)
        if cam is None:
            F = np.empty((0,pixels.shape[1]))
            bias = np.empty(0)
        else:
            F = cam.filters.numpy()
            bias = cam.offsets.numpy()
        h = len(F)
        fx = pixels@F.T
        cuts = -bias/np.where(fx==0,1,fx)
        knots = np.sort(np.c_[np.zeros(n),np.where(fx==0,0,cuts).clip(0,1),np.ones(n)],1)
        index,j = np.nonzero(knots[:,1:]>knots[:,:-1])
        left,right = knots[index,j],knots[index,j+1]
        def hidden(u):
            Y = np.maximum(fx[index]*u[:,None]+bias,0)@A[:,:h].T+b
            if branch != 1:
                Y += (clinical[index]@A[:,h:].T)*u[:,None]
            return Y
        L,R = hidden(left),hidden(right)
        upper = np.maximum(L,R)
        lower = np.minimum(L,R)
        ratio = np.divide(upper, upper-lower, out=(upper>0).astype(float),
                          where=upper>lower).clip(0,1)
        back = (ratio*(right-left)[:,None]*(mix[branch]*(D@net[3].weight.numpy())))@A
        if h:
            gate = (fx[index]*((left+right)/2)[:,None]+bias)>0
            adj = np.zeros((n,h))
            np.add.at(adj,index,back[:,:h]*gate)
            relevance = ((adj@F)*pixels).reshape(image.shape).sum(1)
            for q in range(6):
                result[:,q] += relevance[:,regions==q].sum(1)
        if branch!=1:
            tab = np.zeros_like(clinical)
            np.add.at(tab,index,back[:,h:])
            result[:,6:] += np.add.reduceat(tab*clinical,[0,1,15,17,19,21,23,25],axis=1)
    return result


def require(ok, message):
    if not ok:
        raise ValueError(message)


def assess(case, response):
    s,i,panel,val,y,x,t,regions,mass,k = case
    n = len(t)
    w,prob,attr,plan = response
    for a,shape in zip(response,[(5,),(n,6),(n,14),(n,)],strict=True):
        require(a.dtype==np.float64 and a.shape==shape and np.isfinite(a).all(),'format')
    for a in (w,plan):
        require(np.min(a)>=0 and abs(a.sum()-1)<=1e-10,'simplex')
    require(np.count_nonzero(plan)<=k,'review capacity')
    P = val[:,np.arange(len(y)),y]
    g = .12*w-(P/(w@P)).mean(1)
    require(g@w-g.min()<=1e-7,'calibration')
    q = np.einsum('h,hnc->nc',w,panel.predict(x,t).numpy())/w.sum()
    require(np.max(abs(prob-q))<=1e-9,'prediction')
    truth = verification_attr(panel,w,x,t,regions)
    require(np.max(abs(attr-truth))<=2e-7,'regional explanation')
    contrast = torch.tensor([-1.,1.,1.,-1.,1.,-1.],dtype=x.dtype)/3
    change = ((panel(x,t)-panel(0*x,0*t))@contrast).numpy()
    expected = (w[:4]+w[-1]*np.array([.5,.5,0,0])) @ change
    require(np.max(abs(attr.sum(1)-expected))<=2e-7,'conservation')
    risk = q[:,[1,2,4]].sum(1)
    ix = np.argsort(risk,kind='stable')
    knots = risk[ix[np.searchsorted(np.cumsum(mass[ix]),np.arange(1,6)/6)]]
    sd = np.sqrt(np.sum(mass*(risk-mass.dot(risk))**2))
    tails = expit((risk[:,None]-knots)/max(1.e-4,.08*sd))
    scores = []
    for Z in (q,tails,truth[:,:6],truth[:,6:]):
        mean = mass@Z
        scale = np.sqrt(mass@((Z-mean)**2)).clip(1.e-5)
        scores.append(np.sqrt(np.mean(((plan@Z-mean)/scale)**2)))
    return scores
