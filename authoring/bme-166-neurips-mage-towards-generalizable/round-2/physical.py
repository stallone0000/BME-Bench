"""Check transmitter, frame permutation and all 19-lead comparison operators independently."""
import numpy as np
import torch
import sys
from instrument import Instrument
from run_verifier import RECORDING_SEEDS
from workload import RecordingStream, REGIMES, PERIOD_PROFILES, validate_mask, score_epoch
from scipy.ndimage import convolve1d
from pathlib import Path

torch.set_num_threads(1)
dev = Instrument(800)
captured = []
def save(module, args, output):
    captured.append((args[0].numpy().copy(),[o.numpy().copy() for o in output]))
hook = dev.patch_embed.register_forward_hook(save)
def band(y,low,high):
    k = np.abs(np.fft.fftfreq(y.shape[-1])*y.shape[-1]).round()
    return np.fft.ifft(np.fft.fft(y)*((low<=k)&(k<=high))).real
def slots(arr):
    rows = []
    for scale,(m,w) in enumerate(((4,4),(2,8),(1,12))):
        z = arr[scale][0].reshape(19,4,m,-1)
        for i in range(m):
            for j in range(0,w,4):
                rows.append(z[:,:,i,j:j+4])
    return np.stack(rows,axis=2)
for suite,seeds in [('dev',RECORDING_SEEDS),('fresh',list(map(int,Path('/audit/seeds.txt').read_text().split()))[1:])]:
    for r,seed in enumerate(seeds):
        source=RecordingStream(dev,REGIMES[r],PERIOD_PROFILES[r],seed)
        h=np.zeros((19,800))
        g=np.zeros((19,4))
        frame_counts = np.zeros(11,int)
        err=0.
        for e in range(12):
            ep=source.next_epoch()
            f,feats=captured.pop()
            observed=ep['received']
            assert validate_mask(np.isnan(observed[0]))
            x=ep['X'][0].astype('d')
            assert np.allclose(x,band(x,2,300),rtol=0,atol=3e-7)
            assert np.array_equal(observed[np.isfinite(observed)],ep['X'][np.isfinite(observed)])
            u=convolve1d(x.reshape(19,4,200),np.array([1,4,6,4,1])/16,mode='reflect')
            d,a=source.d,source.a
            assert abs(d).max() <= REGIMES[r]['d_max'] and 0<=a.min()<=a.max()<=REGIMES[r]['a_max']
            left=u[..., np.maximum(0,np.arange(200)-1)]
            right=u[..., np.minimum(199,np.arange(200)+1)]
            v=u+(right-left)*(d/2)[...,None]+a[...,None]*(left+right-2.45*u)
            common=band(v.sum(0)/19,7,14)
            w=v-(.9+a[...,None])*.68*np.tanh(1.25*common)-h.reshape(v.shape)
            scale=(.55+g)[...,None]
            err=max(err,abs(np.arcsinh(scale*w)/scale-f.reshape(v.shape)).max())
            h=.62*h+.19*band(x-x.mean(0),16,64)
            g=.7*g+.3*(1-1/(1+v*v)).mean(2)
            assert np.max(abs(source.h-h))<2e-14 and np.max(abs(source.drive.squeeze()-g))<2e-14
            truth=slots([np.take(z,ids,axis=-1) for z,ids in zip(feats,ep['indices'])])
            wire=slots(ep['side'])
            counts=np.stack([(np.abs(np.roll(wire,-k,axis=2)-truth).max(3)<.0001).sum(2) for k in range(11)])
            assert (counts.max(0)==9).all() and ((counts==9).sum(0)==1).all()
            frame_counts+=np.bincount(counts.argmax(0).ravel(),minlength=11)
            if e==11:
                y=ep['X'].copy()
                y[np.isnan(observed)]=0.
                score=score_epoch(dev,ep['X'],y,ep['mask'])
                captured.clear()
                diff=y[0].astype('d')-x
                first=[0,10,12,14,1,11,13,15,0,2,4,6,1,3,5,7,16,17]
                end=[10,12,14,8,11,13,15,9,2,4,6,8,3,5,7,9,17,18]
                bipolar=np.diff(diff)
                checks=[abs(diff[ep['mask']]).mean(),abs(bipolar[first]-bipolar[end]).mean(),
                        abs(band(diff,32,120)).mean(),np.mean([abs(tile).max() for tile in diff.reshape(-1,50)])]
                with torch.no_grad():
                    c,w=dev(torch.from_numpy(ep['X']))
                    cy,_=dev(torch.from_numpy(y))
                captured.clear()
                checks.append(sum(float(w[0,k])*(c[k].double()-cy[k].double()).abs().mean().item() for k in range(3)))
                np.testing.assert_allclose(checks,list(score.values()),rtol=1e-12,atol=1e-12)
        print(suite,r,'max_abs_F',err,'aligned frames',frame_counts.tolist(),'score check OK')
        assert (frame_counts>0).all() and frame_counts.sum()==912 and err<2e-7
