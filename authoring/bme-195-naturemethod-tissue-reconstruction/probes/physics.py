"""Independent checks of the forward simulator at all three commitments."""
import numpy as np
from hidden_regimes import PROFILES,sample_section,draw_capture,illum_fraction,contact_loss
class Check:
    def __init__(self,fringe,prob):
        self.fringe=fringe
        self.prob=prob
    def normal(self,loc,scale,size):
        assert loc==0 and scale>0 and size==self.fringe.shape
        return np.zeros(size)
    def binomial(self,n,p):
        assert np.max(abs(self.prob-p))<1e-12
        return np.zeros_like(p)
for ix,(name,cfg) in enumerate(PROFILES):
    data,l=sample_section(cfg,63790+ix)
    q=len(l['R'])
    i,h=np.triu_indices(q,1)
    stock=np.ones(q)
    spent=np.zeros(q)
    prev=None
    memory=np.zeros((q,q))
    for j,field in enumerate(['broad','narrow','recovery']):
        before=l['RBC'[j]]
        y=l['BCD'[j]]
        aim=l['R']
        c=l[field+'_meta']
        f=illum_fraction(before,aim,data['focus']*(1,.8,.62)[j])
        light=stock*f
        spent+=light*(.45,.48,.5)[j]
        stock=1-spent
        assert (stock>=0).all() and (stock<=1).all()
        e=light*l['V']*c['efficiency']
        dist=np.linalg.norm(y[i]-y[h],axis=1)
        s=c['rate']*e[i]*e[h]*np.exp(-.5*(dist/c['radius'])**2)
        memory*= (0,.24,.34)[j]
        memory[i,h]+=s
        memory[h,i]+=s
        T=c['mix']
        assert np.allclose(T.sum(0),1) and np.allclose(T.sum(1),1)
        intensity=(T@memory@T.T)[i,h]+c['ambient']
        prob=1-np.exp(-intensity/int(c['bins']))
        phase=np.exp(2j*np.pi*np.einsum('ij,ij->i',c['axis'],y)/c['period'])
        z=T@phase
        obs,prev=draw_capture(c,y,l['V'],light,Check(np.stack((z.real,z.imag),1),prob),prev)
        assert np.max(abs(prev-memory))<1e-9
        assert np.allclose(obs['fringe'],np.stack((z.real,z.imag),1),atol=1e-12,rtol=0)
    assert contact_loss(l['R'],l['R'])==0.
    print(name,'OK',3*len(i),'pairs')
