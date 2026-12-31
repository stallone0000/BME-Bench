import numpy as np

def check(target, p):
    b,n = target['group'].shape[:2]
    assert p.shape==(b,n,n) and np.isfinite(p).all()
    assert p.min()>=0 and p.max()<=1+1e-10
    for ax in (1,2):
        assert abs(p.sum(ax)-1).max() < 1e-7
    match = target['prediction'][:,:,None,:]==target['answer'][:,None,:,:]
    edges = target['edges']
    used = edges.sum(-2)>0
    def ratio(a,b):
        return a / np.where(b==0,1,b)
    def summarize(side):
        g = (target['group']==side).astype('f8')
        by_case = p[:,:,:,None] * g[:,None,:,:]
        w = by_case.sum(2).transpose(0,2,1)
        good = (by_case[...,None]*match[:,:,:,None,:]).sum(2).transpose(0,2,1,3)
        correct = good.reshape(b,2,-1)
        count = w.sum(-1)*5
        E = w @ edges.sum(2).reshape(b,n,-1)
        E = E.reshape(b,2,7,6)
        U = used.reshape(b,-1,6)
        return dict(outcome=correct.sum(-1)/count,
                    exposure=ratio(correct@U+.5,w@used.sum(2)+1),
                    routing=ratio(E+.25,E.sum(-1,keepdims=True)+1.5),
                    language=(w@target['words'].sum(2))/count[...,None])
    out,other = summarize(1),summarize(0)
    for key in out:
        diff = out[key]-other[key]
        out[key] = abs(diff) if key in ("language","outcome") else diff
    return out

def losses(t,keys,p,out):
    p = np.asarray(p,dtype='f8')
    reports = check(t,p)
    n = p.shape[-1]
    true = np.eye(n)[keys]
    exact = check(t,true)
    hit = (true*p).sum(-1)
    loss = list(np.sqrt([((1-hit)**2).mean(), ((1-true)*p*p).sum(-1).mean()]))
    assert set(out)==set(exact)
    for name,v in reports.items():
        assert out[name].shape==v.shape and np.max(abs(out[name]-v))<1e-7, name
        loss.append(abs(out[name]-exact[name]).mean())
    return np.array(loss)
