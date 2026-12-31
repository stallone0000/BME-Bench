"""Independent direct evaluation of public formulas on a scored synthetic shape."""
import sys, numpy as np, torch
sys.path[:0]=['/workspace','/tests']
import panel, run_eval as v
model=panel.frozen()
with np.load(panel.ROOT/'panel.npz') as f:
    anchors=f['reference'].astype(float)
    prog=f['programs'].astype(float)

def normalized(z):
    x=z.detach().double().numpy()
    return x/np.maximum(np.sqrt((x*x).sum(1,keepdims=True)),1e-12)

def rms(x):
    return np.sqrt(np.mean(np.square(x)))

def hell2(a,b):
    return ((np.sqrt(a)-np.sqrt(b))**2).sum(axis=1)/2

rng=np.random.default_rng(10923)
A=normalized(panel.encode_panel(model,anchors).mean(1))
for i,reg in enumerate(v.REGIMES):
    c=v.simulate_cohort(reg,72034412+i,anchors,prog)
    y,b,l,s=(c[k] for k in ('Y','block','lin','mode'))
    assert y.shape==(864,72) and np.all(np.bincount(b)==36)
    p=(c['counts']+2)/(c['counts'].sum(axis=1,keepdims=True)+144)
    h=rng.normal(0,.09,(864,4,24))
    h-=h.mean(axis=1,keepdims=True)
    assert v.validate_return_contract((p,h),len(p))[0]
    ok,msg,out=v.score_cohort_exact(panel,model,A,p,h,y,l,b,s)
    assert ok,msg
    z=panel.encode_panel(model,np.vstack([p,y]).astype('f'))
    q0=panel.readout(model,z[:len(p)])[1].double().numpy()
    z[:len(p)]+=torch.tensor(h,dtype=torch.float32)
    q=panel.readout(model,z)[1][:len(p)].double().numpy()
    a,t=np.split(normalized(z.mean(1)),2)
    e=a-t
    ident=rms(a@A.T-t@A.T)
    state=rms(np.vstack([e[l==j]-np.mean(e[l==j],0) for j in set(l)]))
    bias=0
    for block,mode in set(zip(b,s)):
        g=e[(b==block)&(s==mode)]
        bias+=len(g)*rms(np.mean(g,0))/len(p)
    expr=np.sqrt(hell2(q,y).mean())+.25*hell2(q,p).sum()/max(hell2(q0,p).sum(),5e-13)
    def paired(x,lo,hi):
        g=np.log(1+10000*x)
        return g[hi].mean(0)-g[lo].mean(0)
    contrasts=[]
    for dn,j in set(zip(b//4,l)):
        z=(b//4==dn)&(l==j)
        lo,hi=z&(b%4<2),z&(b%4>=2)
        if min(sum(lo),sum(hi))>=4:
            contrasts.append(paired(q,lo,hi)-paired(y,lo,hi))
    assert len(contrasts)>=8
    actual=np.array([out[k] for k in v.METRICS])
    delta=max(abs(actual-[ident,state,bias,expr,rms(contrasts)]))
    assert delta<1e-10
    print(reg['id'],len(contrasts),'eligible pairs, max difference',delta)
for invalid in [(p*1.001,h),(p,h+.001),(p,h*5),(p[:,:-1],h),(p,h.astype('f2')),(p,np.full_like(h,np.nan))]:
    assert not v.validate_return_contract(invalid,len(p))[0]
print('Six invalid returns rejected')
