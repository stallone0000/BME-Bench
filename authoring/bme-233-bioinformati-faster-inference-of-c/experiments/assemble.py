from pathlib import Path
t=Path('../../tasks')/Path.cwd().name
def part(file,start=None,end=None):
    z=Path(file).read_text()
    return z[z.index(start) if start else 0:z.index(end) if end else None]+'\n'

src=part('opt.py',end='def fit(')+part('tangent.py','def prepare','def evaluate')+part('tangent.py','def basis','def fit2')+part('tangent.py','def als2').replace('            from worst import comp,score','')+part('joint.py','def comp','def best')+part('joint.py','def coupled')
src=src.replace('from scipy.special import logsumexp','').replace('def als2','def initialize').replace('def comp(','''# Differentiate the two weighted projectors, including the residual
# terms that do not cancel for a maximum-entry objective.
def comp(''')
src+='''
def encode(z,x,data):
    u,v=z
    l,h,_,_,_=data
    p=l[:,:,None]*u
    q=h[:,:,None]*v
    a=x*l[:,:,None]*h[:,None,:]
    left=np.linalg.pinv(p)@a
    right=a@transpose(np.linalg.pinv(q))
    c=left@transpose(np.linalg.pinv(q))
    du=(right-p@c)/l[:,:,None]
    dv=(transpose(left)-q@transpose(c))/h[:,:,None]
    return u,v,c,du[1:],dv[1:]
'''
intro=part('joint.py','def best','    def pre').replace('best(x,r,ns,f,raw=False)','pack(x,f,ns,r)').replace('base,z=als2','_,z=initialize')
oracle=part('joint.py','    def pre','    def fun')+part('joint.py','    def fun(delta,power):\n        res,grad=comp(z+','def coupled').replace('if not raw: res','res').replace('2*scale*res*w/s if raw else ','').replace('return np.max(np.abs(apply(comp(z,data)[0])),axis=(0,2,3))*x.shape[1]','return encode(z,x,data)')
oracle=oracle.replace('[(180,200),(45,250),(9,300),(1.5,360),(.3,360)]','[(180,160),(45,180),(9,210),(1.5,230),(.3,250)]')
(t/'solution/lift.py').write_text(src+intro+oracle)
strong='''
    # Iteratively reweighted least squares on the joint residual tensor.
    # Keep the best supremum loss across all inner and outer iterates.
    best=[np.inf,z]
    def evaluate(flat):
        current=flat.reshape(size)
        res,adjoint=comp(current,data)
        error=apply(res)
        peak=np.max(np.abs(error))
        if peak<best[0]:
            best[:]=peak,current.copy()
        return (weight*error**2).sum(),adjoint(backward(2*weight*error))
    weight=np.ones((2,5,x.shape[1],x.shape[1]))
    for i in range(30):
        opt=minimize(evaluate,z.ravel(),jac=True,method='L-BFGS-B',
            options=dict(maxiter=30,maxcor=14,ftol=1e-13,gtol=1e-10))
        z=np.linalg.qr(opt.x.reshape(size))[0]
        residual=np.abs(apply(comp(z,data)[0]))
        weight*=np.maximum(residual/residual.max(),.02)**(.85 if i<10 else .55)
        weight=weight/weight.max()+1e-7
    return encode(np.linalg.qr(best[1])[0],x,data)
'''
Path('a-controls/strong_competent_baseline.py').write_text(src+intro+strong)
Path('a-controls/decoupled_or_static.py').write_text(src[:src.index('def initialize')]+src[src.index('def encode'):]+'''
def pack(x,f,ns,r):
    u,_,v=np.linalg.svd(x[0])
    return encode((u[:,:r],v[:r].T),x,prepare(ns,x,r))
''')
