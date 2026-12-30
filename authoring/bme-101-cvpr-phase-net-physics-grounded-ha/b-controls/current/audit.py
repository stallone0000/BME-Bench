import numpy as np
import torch
from camera import recording
from core import Readout
import fixed
model=Readout().double()
rng=np.random.default_rng(321)
maxerr=0
for row in range(12):
    for j in range(4):
        data=recording(row,j)
        original=fixed.recording(row,j)
        for a,b in zip(data,original):
            np.testing.assert_array_equal(a,b)
        f=data[0].reshape(840,64,8)
        visible=f[:,:,0]>0
        n=visible.sum(axis=1)
        assert ((n==0)|(n>=32)).all() and n[:90].min()>=32
        edges=np.flatnonzero(np.diff(np.r_[False,n==0,False]))
        assert len(edges)==8 and edges[0]>=120 and edges[-1]<=834 and (edges[1::2]-edges[::2]).max()<=30
        logits=rng.uniform(-.6,.6,visible.shape)
        tensors=(torch.from_numpy(data[0]),torch.from_numpy(logits.reshape(-1,8,8)))
        feat,w=model(*tensors)
        cutoff=edges[1]+1
        prefix=model(*(v[:cutoff] for v in tensors))[0]
        torch.testing.assert_close(prefix,feat[:cutoff],rtol=0,atol=1e-12)
        prob=np.exp(logits)*visible
        prob/=np.where(n,prob.sum(1),1)[:,None]
        np.testing.assert_allclose(prob,w.numpy().reshape(840,64),atol=1e-14)
        r,g,b=-np.log(np.maximum(f[:,:,:3],1e-8)/f[:,:,3:6]).transpose(2,0,1)
        y=(g-.5*(r+b))/f[:,:,6]
        raw=(prob*y).sum(1)
        spread=np.sqrt((prob*(y-raw[:,None])**2).sum(1))
        gate=1/(1+np.exp(-.5-1.5*spread))
        out=[]
        for u in (raw,np.diff(raw,prepend=raw[0])):
            context=np.convolve(u,[-.375,.25,.125])[:840]
            out.append(np.maximum(-32,u+16*np.tanh(context/16)*gate))
        expected=np.column_stack((*out,spread,n>0))
        maxerr=max(maxerr,np.max(abs(feat.numpy()-expected)))
assert maxerr<1e-12
print('48 exact fixtures, outage bounds, prefix comparisons and independent readout checks passed. Max error',maxerr)
