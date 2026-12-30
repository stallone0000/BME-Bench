"""Independent checks of acquisition, packet ordering and retained model layers."""
import numpy as np
import torch
from instrument import Instrument
from workload import REGIMES,generate_recording
from scipy.ndimage import convolve1d

class Capture:
    def __init__(self):
        self.module=Instrument(800)
        self.inputs=[]
        self.outputs=[]
    def patch_embed(self,f):
        self.inputs.append(f.numpy().copy())
        codes=self.module.patch_embed(f)
        self.outputs.append([p.numpy() for p in codes])
        return codes

torch.manual_seed(240)
for spec in REGIMES:
    obs=Capture()
    epochs=generate_recording(obs,spec,12)
    h=np.zeros((1,19,800))
    worst=0.
    mismatch=0.
    num=0
    for ep,f,channels in zip(epochs,obs.inputs,obs.outputs):
        raw=ep['received']
        x=ep['x'].astype('d')
        assert np.array_equal(x[~ep['mask']],raw[~ep['mask']])
        assert np.all(np.isnan(raw)==ep['mask'])
        assert np.max(abs(np.mean(x*x,-1)-1))<1e-7
        spectrum=np.fft.rfft(x)
        spectrum[...,2:301]=0
        assert np.linalg.norm(np.fft.irfft(spectrum),axis=-1).max()<2e-6
        u=convolve1d(x.reshape(-1,200),np.array([1,4,6,4,1])/16,mode='reflect')
        left=np.roll(u,1,axis=-1)
        right=np.roll(u,-1,axis=-1)
        left[:,0]=u[:,0]
        right[:,-1]=u[:,-1]
        A=np.stack(((right-left)/2,right+left-2.45*u),axis=-1)
        y=(f+h).reshape(-1,200)-u
        coef=np.linalg.solve(A.transpose(0,2,1)@A,A.transpose(0,2,1)@y[...,None])
        err=abs(y-(A@coef)[...,0]).max()
        assert err<6e-7
        worst=max(worst,err)
        for j,(lo,hi) in enumerate([spec.d_range,spec.a_range]):
            assert np.all((lo-2e-6<=coef[:,j]) & (coef[:,j]<=hi+2e-6))
        # Independent bandpass over the full two-sided DFT.
        omega=np.abs(np.fft.fftfreq(800,1/200))
        car=x-x.mean(axis=1,keepdims=True)
        h=.62*h+.19*np.fft.ifft(np.fft.fft(car)*((omega>=4)&(omega<=16))).real
        groups=[]
        for idx,side,sd,clean,hp in zip(ep['indices'],ep['side'],ep['sigma'],channels,[4,8,12]):
            assert np.unique(idx).size==len(idx)
            assert np.all((sd[:hp]>=5e-6)&(sd[:hp]<=8e-6))
            assert np.all((sd[hp:]>=.004)&(sd[hp:]<=.007))
            assert np.all(sd.reshape(-1,4)==sd[::4,None])
            noise=(side-clean[...,idx])[...,:hp].reshape(19,4,-1,4)
            groups.append(np.max(np.abs(noise),-1))
        packet_peak=np.concatenate(groups,axis=-1)
        assert packet_peak.shape==(19,4,11)
        assert np.all((packet_peak>.001).sum(-1)==2)
        num+=int((packet_peak>.001).sum())
    print(spec.name,len(epochs),num,'damaged precision packets, maximum transfer fit residual',worst)
