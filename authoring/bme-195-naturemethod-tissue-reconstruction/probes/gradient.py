"""Check the three complete adjoints on generated sections, against central differences."""
from models.engine import Section,inputs
from models.model import Model
from hidden_regimes import sample_section,PROFILES,draw_capture,illum_fraction
import numpy as np
rng=np.random.default_rng(3917)
for name,cfg in PROFILES:
    data,l=sample_section(cfg,int(rng.integers(2**31)))
    model=Model(data)
    caps=[]
    state=[1.,None]
    errors=[]
    def predict(t,y):
        p=model(inputs(data,t,y,caps))
        if t in (7,4,1):
            v=np.concatenate((model.maps.ravel(),model.gains/12,np.ravel(model.coeff)/.16))
            v+=rng.normal(0,.001,len(v))
            loss,g=model.joint(caps,v,1.)
            for d in rng.standard_normal((5,len(v))):
                d/=np.linalg.norm(d)
                h=3e-6
                num=(model.joint(caps,v+h*d,1.)[0]-model.joint(caps,v-h*d,1.)[0])/(2*h)
                errors.append(abs(num-g@d)/max(1,abs(g@d)))
        if t in (8,5,2):
            j=len(caps)
            f=illum_fraction(l["RBC"[j]],p,(1,.8,.62)[j]*l["focus"])
            c,state[1]=draw_capture(l[["broad_meta","narrow_meta","recovery_meta"][j]],l["BCD"[j]],l["V"],state[0]*f,rng,state[1])
            caps.append(c)
            state[0]=state[0]*(1-(.45,.48,.5)[j]*f)
        return p
    Section(data,predict).run()
    print(name, 'max relative error',max(errors))
    assert max(errors)<1e-4
