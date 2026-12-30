"""Independent check of transmission against the receiver contract."""
import numpy as np
from scipy.ndimage import convolve1d
import regimes
from instrument import Instrument
import torch
from pathlib import Path
from hashlib import sha256

build = regimes.build_epoch
seen = []

def capture(patch, spec, h, drift, layout):
    seen.append((drift.copy(),h.copy()))
    return build(patch, spec, h, drift, layout)

regimes.build_epoch = capture
torch.set_num_threads(1)
ref = Instrument(800)
for seed in [regimes.SEED, int(Path('/audit/validation.seed').read_text())]:
    peak = residual = 0.
    joined = sha256()
    for profile, (_,k,z,a) in enumerate(regimes.PROFILES):
        history = np.zeros((1,19,800))
        count = 0
        for epoch in regimes.stream(ref,profile,seed):
            count += 1
            x = epoch['X'].astype('d')
            joined.update(x.tobytes())
            peak = max(peak,abs(x).max())
            assert np.max(abs((x**2).mean(axis=-1)-1)) < 2e-7
            fft = np.fft.rfft(x)
            fft[...,2:301] = 0
            residual = max(residual,abs(np.fft.irfft(fft)).max())
            assert np.linalg.norm(np.fft.irfft(fft),axis=-1).max() <= 2**-24*np.sqrt(800.01)
            received = epoch['received']
            m = np.isnan(received)
            assert (m.reshape(-1,50).sum(1)==20).all()
            assert np.array_equal(received[~m],x[~m])
            (skew, load), actual = seen.pop()
            assert abs(skew).max()<=z and load.min()>=0 and load.max()<=a
            assert np.max(abs(history-actual))<2e-14
            u = convolve1d(x.reshape(19,4,200),np.array([1,4,6,4,1])/16,mode='reflect')
            velocity = np.gradient(u,axis=-1)
            velocity[...,[0,-1]] *= .5
            response = convolve1d(u,[1,-2.45,1],mode='nearest')
            v = u+skew[...,None]*velocity+load[...,None]*response
            features = ref.patch_embed(torch.from_numpy((v.reshape(x.shape)-history).astype('f')))
            hi = []
            for g,(full,idx,side,sigma,words) in enumerate(zip(features,epoch['indices'],epoch['side'],epoch['sigma'],(4,8,12))):
                assert len(idx)==len(set(idx))==k[g] and idx.min()>=0 and idx.max()<64
                assert sigma[:words].min()>=5e-6 and sigma[:words].max()<=8e-6
                assert sigma[words:].min()>=.004 and sigma[words:].max()<=.007
                assert np.all(np.diff(sigma.reshape(-1,4),axis=-1)==0)
                err = side-full.numpy()[...,idx]
                hi.append(np.max(abs(err[...,:words].reshape(19,4,-1,4)),axis=-1))
            # Packet separation check is on these fixed draws, never a grading rule.
            assert ((np.concatenate(hi,axis=-1)>1e-3).sum(-1)==2).all()
            power = np.fft.rfft(x)
            power[...,:16]=power[...,65:]=0
            low = np.fft.irfft(power)
            history = .62*history + .19*(low-low.mean(axis=1,keepdims=True))
        assert count == 12
    assert peak < 12
    print(peak,residual,seed,joined.hexdigest(), '48 epochs, 3648 electrode-seconds OK')
