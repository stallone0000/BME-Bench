"""Enumerate all program trajectories. Refit each prefix from scratch with
direct Net calls and a dense six-dimensional covariance."""
import sys,itertools
sys.path[:0]=['/workspace','/tests']
import numpy as np,torch
import transfer as tr,edges,verify_worker as worker
torch.set_num_threads(1)

def dense(stream):
    base=stream[0][0]
    Z=np.vstack((np.eye(4),-np.eye(4)))
    nets=[tr.model(base,z) for z in Z]
    prior=np.exp([-.5*tr.penalty(base,z).item() for z in Z])
    binding=np.stack([edges.network(n,np.zeros((4,4)),2)[0] for n in nets])
    ids=list(itertools.product(range(8),range(8),*([range(3)]*max(0,len(stream)-2))))
    ia,ib,*states=np.array(ids).T
    weight=prior[ia]*prior[ib]
    epochs=[ia,ib]
    pi=0
    for e,mode in enumerate(states,2):
        c=stream[e][0]
        logits=np.einsum('kij,nij->nk',c['drive'],binding[epochs[e-2]])+c['bias'][pi]
        prob=np.exp(logits)
        weight*=prob[np.arange(len(ids)),mode]/prob.sum(axis=1)
        new=np.einsum('nij,nj->ni',c['programs'][mode],Z[epochs[e-2]])
        epochs.append(np.argmax(new @ Z.T,axis=1))
        pi=mode
    p=weight[:,None]*np.repeat(base['start']/2.,2)
    echoes=np.concatenate([c['echo'] for c,_ in stream])[2:]
    j=0
    H=O=np.eye(8)[ia]
    for e,(c,_) in enumerate(stream):
        mode=states[e-2] if e>=2 else np.zeros(len(ids),int)
        for g in range(len(c['y'])):
            if j:
                M=c['move'][g-1] if g else c['bridge']
                P=np.zeros((12,12))
                for h,k in itertools.product(range(12),repeat=2):
                    P[h,k]=M[h//2,k//2]*(.5 if h//2!=k//2 else c['keep'][g] if h==k else 1-c['keep'][g])
                p=p@P
            a,b=np.concatenate((c['retain'][None],c['alternate']))[mode,g].T[:,:,None]
            H=a*H+(1-a)*np.eye(8)[epochs[e]]
            O=b*O+(1-b)*H
            C=c['cov'][g]
            observed=c['y'][g]
            off=c['shift'][g]
            paired=j<len(echoes)
            if paired:
                observed=np.r_[observed,echoes[j]]
                off=np.r_[off,c['tap_shift'][g]]
                s=c['scale'][g]
                r=c['rho'][g]*s
                C=np.block([[C,C*r],[C*r,C*s*s]])
            inv=np.linalg.inv(C)
            for k,order in enumerate(itertools.permutations(range(3))):
                re=c['re'][g,list(order)]
                x=c['tf'][g]
                dist=np.where(re==0,0,(re-x@c['load'])/c['scatter'])
                X=torch.from_numpy(np.c_[x,re])
                f=np.stack([net(X).numpy().ravel() for net in nets])
                pred=np.c_[O@f,H@f] if paired else O@f
                for bit,sign in enumerate((-1,1)):
                    err=observed-pred-sign*off
                    q=((err@inv)*err).sum(1)
                    burst=c['burst']
                    p[:,k*2+bit]*=np.exp(-.5*(dist**2).sum())*((1-burst)*np.exp(-q/2)+burst*np.exp(-q/32)/4**len(C))
            p/=p.sum()
            j+=1
    return p.sum(1)@Z[epochs[len(stream)-1]]

with torch.no_grad():
    peak=0
    for rid,cfg in worker.REGIME_CONFIGS.items():
        _,stream=worker.generate_stream(np.random.default_rng(6057+rid),dict(cfg,dk_choices=[(4,1)],n_range=(2,3)))
        state={}
        for i,(c,_) in enumerate(stream):
            actual=tr.infer(dict(c,state=state))
            expected=dense(stream[:i+1])
            peak=max(peak,np.max(np.abs(actual-expected)))
        print('regime',rid,'cumulative max',peak)
    assert peak<1e-8
