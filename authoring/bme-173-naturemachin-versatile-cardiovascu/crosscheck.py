"""Exhaustive forecast comparison, including impossible latent states."""
import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from reference import Device,ReferenceDiffModel,ExactReferenceFilter,simulate_stream
from workloads import make_route_packet,synth_diverse_phantom
from engine import Engine
rng=np.random.default_rng(5175058)
net=ReferenceDiffModel()
eng=Engine().eval()
for G,D,H,K,R,Q,W in [(2,3,3,8,3,7,4),(1,2,1,2,1,2,1),(2,2,2,4,2,5,3)]:
    chs,tgt=[2,0,1],1
    beats,atlas,gap=synth_diverse_phantom(rng,net,chs,tgt,K,rest_gap=(10,39))
    probe=rng.standard_normal((R,64)).astype('f')
    paths,F=net.replay(tgt,chs,atlas,gap,probe)
    params=dict(G=G,D=D,H=H,Q=Q,alarm=W,sigma0=.24,tap=.42,burst=.22,
                cardio_stay=.38,sens_q=.6,d_contrast=[1.1,.9,.6],link_err0=.04,
                link_era0=.16,link_err1=.23,link_era1=.38)
    a,_=make_route_packet(rng,chs,tgt,atlas,gap,probe,F,beats[:,tgt,:],params)
    a['burstprob'][:,0]=[0.,.3,1.,.86]
    a['retry'][1,-1]=1.
    a['dump'][2]=0
    a['dump'][3]=Q-1
    got=eng.start(a)
    np.testing.assert_allclose(got,paths,rtol=0,atol=3e-5)
    filt=ExactReferenceFilter(a,F)
    z=eng.stream.risk.reshape(4,W+1,G,D,K,H,R,Q,2,6)
    z=z.transpose(0,2,3,5,4,6,7,8,1,9).reshape(filt.risk.shape)
    np.testing.assert_allclose(z,filt.risk,atol=1e-12,rtol=0)
    print('dimensions',filt.dims,'laws',z.size//6,'max error',abs(z-filt.risk).max(),flush=True)
    if K<8:
        Y,S,_=simulate_stream(rng,a,F,7,11)
        peak=0.
        for y,s in zip(Y,S):
            m,u=eng.step(y,s)
            rm,ru=filt.step(y,s)
            peak=max(peak,np.max(abs(m-rm)),np.max(abs(u-ru)))
        print('11 beats, max online error',peak)
        assert peak<1e-12
print('crosscheck OK')
