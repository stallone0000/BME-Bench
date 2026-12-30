
import subprocess
import numpy as np
from scipy.optimize import minimize

def search(trees):
    cmd=[]
    for A,G,L in trees:
        k,h=L.shape
        n=len(A)-h
        p=A[:,1:].argmax(0).numpy()
        w=np.zeros(n,dtype=int)
        np.add.at(w,p[n-1:],1<<L.argmax(0).numpy())
        cmd.extend([f'{n} {k}']+[f'{i} {j}' for i,j in zip([-1,*p],w)])
    raw=subprocess.check_output(['/workspace/expand'],input=('\n'.join(cmd)+'\n').encode())
    offset=0
    for A,G,L in trees:
        n=len(A)-L.shape[1]
        count=int.from_bytes(raw[offset:offset+4],'little')
        offset+=4
        data=np.frombuffer(raw,dtype='u1',count=count*(n+3),offset=offset).reshape(count,-1)
        offset+=data.size
        triples,inv=np.unique(data[:,:3]@np.array([65536,256,1]),return_inverse=True)
        triples=(triples[:,None]>>[16,8,0])&255
        ids=torch.arange(len(triples))
        keep=filter_batch_pareto((ids,ids,A,None,torch.tensor(triples.T)))[0]
        yield data[np.isin(inv,keep.numpy()),3:]

def features(tree,O,Y,metrics=False):
    A,G,L=tree
    b,n=Y.shape
    k=len(O)
    u,v=A.nonzero(as_tuple=True)
    labels=np.column_stack((Y,np.broadcast_to(L.argmax(0).numpy(),(b,L.shape[1]))))
    a=labels[:,u.numpy()]
    d=labels[:,v.numpy()]
    r,t=np.where(a!=d)
    def tally(h,first):
        return np.bincount((r*h+first)*k+d[r,t],minlength=b*h*k).reshape(b,h,k)
    site=tally(k,a[r,t])
    if metrics:
        adj=torch.from_numpy(site).double()
        m=vutil.migration_number(adj)
        s=vutil.seeding_site_number(adj)
        c=vutil.comigration_number_approximation(adj)
        # Mark each ancestral arrival at most once, including repeats at leaves.
        path=vutil.path_matrix_dense(A,True)[v][:,v].numpy()
        for i in np.flatnonzero(path.any(1)):
            desc=np.flatnonzero(path[i])
            c+=torch.from_numpy((a[:,i]!=d[:,i]) & ((a[:,desc]==a[:,i,None]) &
                              (d[:,desc]==d[:,i,None])).any(1))
        g=((a!=d)@(-np.log(G[u,v].numpy()+.01)))/m.numpy()
        o=vutil.organotropism_score(O,adj,torch.eye(k)[0],b).numpy()
        return np.stack((m.numpy(),c.numpy(),s.numpy()),axis=1),g,o
    carrier=tally(n,u.numpy()[t])
    return [np.eye(k,dtype='u1')[Y],carrier.any(2),site,carrier]

def distribution(cost):
    return vutil.stable_softmax(torch.from_numpy(-cost)).numpy()

def calibrate(stats):
    summary=[]
    for X,g,o in stats:
        target=.5*(distribution(7*g)+distribution(4*o))
        P,counts=np.unique(X.astype(int)@np.array([65536,256,1]),return_counts=True)
        P=(P[:,None]>>[16,8,0])&255
        summary.append((P,np.log(counts),target@X))
    def objective(t):
        f=.04*t@t
        grad=.08*t
        for P,h,z in summary:
            v=h-P@t
            f+=(np.logaddexp.reduce(v)+z@t)/len(summary)
            grad+=(z-distribution(-v)@P)/len(summary)
        return f,grad
    sol=minimize(objective,[1/3]*3,method='SLSQP',jac=True,
            constraints={'type':'eq','fun':lambda t:t.sum()-1,'jac':lambda t:np.ones(3)},
            bounds=[(0,1)]*3,options={'ftol':1e-13})
    return sol.x

def panel(tree,O,Y,prob):
    b,n=Y.shape
    blocks=[]
    for feat,w in zip(features(tree,O,Y),[1.,1.,1.,1.]):
        F=feat.reshape(b,-1)
        F=F[:,F.max(0)!=F.min(0)].astype(float)
        blocks.append((F-prob@F)*np.sqrt(w))
    F=np.ascontiguousarray(np.hstack(blocks),dtype='f')
    idx,wt=compress(F,prob)
    return [(Y[i].tolist(),float(w)) for i,w in zip(idx,wt) if w>1e-9]

def infer(trees,organs):
    labels=list(search(trees))
    stats=[features(t,o,y,True) for t,o,y in zip(trees,organs,labels)]
    theta=calibrate(stats)
    panels=[panel(t,o,y,distribution(3*(x@theta)+2*g+d))
            for t,o,y,(x,g,d) in zip(trees,organs,labels,stats)]
    return theta.tolist(),panels
