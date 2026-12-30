"""Cross-check native objective and derivatives against frozen PyTorch replay."""
import sys
sys.path[:0] = ['/workspace','/tests']
import torch, numpy as np
from cell import Cell
from diffusion import _native
from paths import trajectories
from cohorts import generate_cohort, COHORT_SPECS, load_block_weights, replay, extract_block_scalars
torch.set_num_threads(1)
rng=np.random.default_rng(237891)
with torch.no_grad():
    for spec in COHORT_SPECS:
        d=generate_cohort(spec,1)
        b=Cell().double().eval()
        load_block_weights(b,d['block_weights'])
        cr,ca,sr,sa=extract_block_scalars(b)
        x,y=[d['cells'][0][k] for k in ('rna','atac')]
        base,c,_,outs,var=trajectories(b,x,y,cr,ca)
        tensors=torch.from_numpy(x),torch.from_numpy(y)
        dense,_=replay(b,None,*tensors,None)
        i=np.arange(24)
        support=(i[:,None]-i)%24<8
        rows,cols=np.nonzero(np.vstack((support,support.T)))
        ptr=np.arange(49,dtype='i')*8
        col=cols.astype('i')
        args=[a.ctypes.data for a in (base,c,outs,var,ptr,col)]
        w=rng.uniform(.04,.16,len(rows))
        g=np.zeros_like(w)
        val=_native.evaluate(*args,w.ctypes.data,g.ctypes.data)
        def loss(weights):
            u=np.zeros((48,24))
            u[rows,cols]=weights
            W=torch.from_numpy(np.stack((u[:24],u[24:].T)))
            sparse,_=replay(b,b,*tensors,W)
            e=sparse-dense
            return (e[:2].square().sum()+.6*e[:2,-2:].square().sum()+
                    .34**2*((e[2]/(cr*sr)).square().sum()+(e[3]/(ca*sa)).square().sum())+
                    2*((e[0,-2:,2]-e[0,-2:,0]).square().sum()+
                       (e[1,-2:,1]-e[1,-2:,0]).square().sum())).item()
        assert abs(loss(w)-val)<1.e-9
        errors=[]
        for _ in range(5):
            vec=rng.normal(size=w.shape)
            vec/=np.linalg.norm(vec)
            fd=(loss(w+1e-6*vec)-loss(w-1e-6*vec))/2e-6
            errors.append(abs(fd-g@vec)/max(1.,abs(fd)))
        print(spec.cohort_id,abs(loss(w)-val),max(errors))
        assert max(errors)<1e-5
