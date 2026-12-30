"""Parity with the pinned engine, independent measurement checks and hard failures."""
import numpy as np
from judge import metrics, geometry, drift
import vpr, component, cine
from phantom import phantom, REGIMES, reference

def independent(c,p,g,s,dt,h,shape):
    def observations(a):
        y,x=np.indices(shape)
        masks=[]
        for (cy,cx),(i,o) in zip(c,a):
            angle=np.degrees(np.arctan2(y-cy,x-cx))%360
            d=np.hypot(y-cy,x-cx)
            inside=[d<np.interp(angle,np.arange(0,360,5),r,period=360) for r in (i,o)]
            masks.append([inside[0],inside[1]&~inside[0]])
        sector=np.array([[np.mean(z[:,j:j+12],axis=1) for j in range(0,72,12)]
                         for z in a]).reshape(3,len(h),6,2)*s
        vol=np.array([np.pi*s*s*h[k]*sum(np.dot(z,z)/72 for z in a[k::len(h),0])
                      for k in range(len(h))])
        return (np.array(masks),np.diff(np.r_[vol,vol[0]])/dt,vol.mean(),
                sector[:,:,:,1]-sector[:,:,:,0],(sector[1:]-sector[:-1])/h[None,:,None,None])
    m,f,_,w,d=observations(p)
    n,q,v,u,b=observations(g)
    def rms(z): return np.linalg.norm(z.ravel())/np.sqrt(z.size)
    dice=(1-2*(m&n).sum((2,3))/(m.sum((2,3))+n.sum((2,3)))).mean(0)
    return np.array([*dice,rms(f-q)/v,rms(w-u),rms(d-b)])

raw=vpr.VisualPlausibilityRefiner.from_file('/source/assets/target_dist.json','MRI-Cardiac')
new=component.ComponentRefiner.from_file('/workspace/cardiac.json','MRI-Cardiac')
count=scores=errors=track_errors=0
cases=[]
for i,name in enumerate(REGIMES):
    data,truth=phantom(name,np.random.SeedSequence([17031,i,0]))
    s,dt,new.mixing,new.depth=data[3:]
    frames=[]
    for t,(im,lab,pr) in enumerate(zip(*data[:3])):
        args=dict(image=im[None],label_targets={1:'left ventricle',2:'myocardium'},
                  probabilities={1:pr[None,0],2:pr[None,1]})
        old_mask,old_report=raw.refine(lab[None],**args)
        mask,report=new.refine(lab[None],**args)
        assert np.array_equal(mask,old_mask) and report==old_report
        count+=1
        scores+=report['scored_component_count']
        row=cine.inspect_frame(new,im,lab,pr)
        frames.append(row[::-1] if t%2 else row)
        pick=max(row,key=lambda pair: sum(c['log_score'] for c in pair))
        errors+=int(np.linalg.norm(np.subtract(pick[0]['center'],[truth[0][t],truth[1][t]]))>6)
    seen=new.associate(tuple(frames),s,dt)
    picked=np.array([row[j][0]['center'] for row,j in zip(frames,seen)])
    c,p=cine.reconstruct(*data)
    assert np.array_equal(c,picked)
    cases.append((data,c,p))
    g=reference(truth,c)
    shape=data[0].shape[1:]
    args=(c,s,dt,new.depth)
    assert drift(g,s,new.depth)<.001 and drift(p,s,new.depth)<.001
    assert geometry(p,c,shape)
    assert np.all(metrics(g,g,*args)==0)
    assert np.max(abs(independent(c,p,g,s,dt,new.depth,shape)-metrics(p,g,*args)))<1e-11
    try: reference(truth,c+7)
    except ValueError: pass
    else: raise AssertionError('wrong identity')
    bad=g.copy()
    bad[0,0,0]=bad[0,1,0]
    assert not geometry(bad,c,shape)
    bad=g.copy()
    bad[-1,1,-1]=34
    assert not geometry(bad,c,shape)
    bad=g.copy()
    bad[0,1]+=1
    assert drift(bad,s,new.depth)>.001
    check=metrics(bad,g,*args)
    assert abs(check[3]-s/np.sqrt(len(c)))<1e-10
    assert abs(check[4]-s/(2*np.sqrt(len(new.depth))*new.depth[0]))<1e-10
    assert np.max(abs(independent(c,bad,g,s,dt,new.depth,shape)-check))<1e-11
for data,c,p in reversed(cases):
    cc,pp=cine.reconstruct(*data)
    assert cc.tobytes()==c.tobytes() and pp.tobytes()==p.tobytes()
print(count, 'matching masks and full reports,',scores, 'component scores')
print('independent max-density errors',errors,'joint errors 0, shuffled track identical')
print('Metric crosscheck (full frame), geometry, association, mass, reverse replay passed for all',len(REGIMES),'regimes')
