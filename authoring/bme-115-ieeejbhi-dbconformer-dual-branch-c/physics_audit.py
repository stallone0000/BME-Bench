"""Private check on yielded phantom frames and clean decoder branch sensitivity."""
import numpy as np
import torch
from sessions import session
from blocks import Backbone

torch.set_num_threads(1)
net=Backbone().load_calibration('/workspace/calibration.bin')
times=np.arange(1024)/256
grid=np.delete(np.indices((3,7)).reshape(2,-1).T,3,axis=0)
pairs=[(i,j) for i in range(20) for j in range(i+1,20) if abs(grid[i]-grid[j]).sum()==1]
B=np.maximum(1-abs(np.arange(9)[:,None]-2*times),0)
Q=np.linalg.pinv(B)
aligned=[]
darks=[]
for idx in range(12):
    stream=session(idx)
    starts=[]
    cov=0
    for j,(p,x,g) in enumerate(stream):
        state=stream.gi_frame.f_locals
        reset=p['pilot'].any()
        if reset:
            starts.append(j)
            previous=np.zeros(20)
            init=state['base'].ravel()
        inj=np.zeros_like(x)
        for c in range(20):
            for start in ([0,512] if reset else []):
                T=times[start:start+128]
                inj[c,start:start+128]=2.8*np.sin(128*np.pi*T)+9*np.sin((152+4*c)*np.pi*T)
        U=state['raw']
        lhs=U.copy()
        assert len(pairs)==len(state['h']) and np.all((0<=state['h'])&(state['h']<=.62))
        for (i,k),conductance in zip(pairs,state['h']):
            flow=conductance*(U[i]-U[k])
            lhs[i]+=flow
            lhs[k]-=flow
        np.testing.assert_allclose(lhs,x+inj,atol=1e-11)
        delayed=np.roll(U,1,axis=1)
        delayed[:,0]=previous
        previous=U[:,-1]
        pickup=state['preamp']-U-state['delay']*(delayed-U)
        design=np.vstack([u*B for u in p['aux']])
        np.testing.assert_allclose(pickup,pickup@np.linalg.pinv(design)@design,atol=1e-9)
        knots=g@Q
        np.testing.assert_allclose(knots[:,0],init,atol=1e-10)
        np.testing.assert_allclose(g,knots@B,atol=1e-10)
        q=np.add.reduceat(state['preamp']**2, np.arange(0,1024,128),axis=1)/128
        np.testing.assert_allclose((knots[:,1:]-.42*knots[:,:-1])/(.58*state['base']),.6+.69*36/(36+q),atol=1e-10)
        init=knots[:,-1]
        assert p['valid'].any() and (~p['valid']).any() and not p['y'][~p['valid']].any()
        np.testing.assert_allclose(p['modes']@p['modes'].T@x,x,atol=1e-10)
        assert abs(np.fft.rfft(x)[:,np.r_[0:16,161:513]]).max()<1e-9 and abs(x).max()<100
        cov+=np.cov(x)
        d,u=np.linalg.eigh(cov/(j+1)+np.eye(20))
        aligned.append((u/np.sqrt(d))@u.T@x)
    assert starts[0]==0 and len(starts)==2
    darks.extend([starts[1]-1,5-starts[1]])
print('grid edges',len(pairs),'verified windows',len(aligned),'silent windows per configuration',darks)
with torch.inference_mode():
    v=torch.tensor(np.array(aligned),dtype=torch.float32)
    t=net.temporal_transformer(net.embedding(v)+net.pos_embedding_temporal).mean(1)
    s=net.spatial_transformer(net.channel_embedding(v)+net.pos_embedding_spatial)
    weights=net.spatial_attn_pool(s).softmax(1)
    h=(s*weights).sum(1)
    def margin(time,space):
        y=net.classifier(torch.cat((time,space),1))[1]
        return y[:,1]-y[:,0]
    m=margin(t,h)
    print('confident',int((m.abs()>=3).sum()),'negative',int((m<0).sum()),'positive',int((m>0).sum()))
    for name,alt in [('zero temporal',margin(t*0,h)),('zero spatial',margin(t,h*0)),('uniform',margin(t,s.mean(1)))]:
        print(name,'RMS margin effect',(alt-m).square().mean().sqrt().item())
