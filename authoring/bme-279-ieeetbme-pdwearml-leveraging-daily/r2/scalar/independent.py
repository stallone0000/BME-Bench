"""Independent literal per-window readout against the supplied kernels."""
from verify import MetricAccumulator
from kernels import FeatureExtractWithProcess1, get_psd_values, get_autocorr_values
from workloads import generate_triplet,reference_operator
import numpy as np
rng=np.random.default_rng(29083)
for fs in (100,200):
    n=fs*21
    L=3*fs//2
    for regime in range(4):
        raw,X = generate_triplet(regime,999,fs)
        Y = X*.85 + rng.normal(0,.015,X.shape)
        np.testing.assert_allclose(FeatureExtractWithProcess1(raw[0],fs)[:,:3],reference_operator(raw[0],fs),rtol=0,atol=1e-13)
        scores={k:[] for k in 'EQACPD'}
        def rms(x):
            return np.linalg.norm(x)/np.sqrt(L)
        def c(x):
            lag=sum(get_autocorr_values(axis-axis.mean(),L,fs)[1] for axis in x.T)
            return np.sqrt(max(0,max(lag[13*fs//100:3*fs//10+1]))/L)
        def ps(x):
            f,s=get_psd_values(x.T,L,fs)
            return np.sqrt(s[:,(f>=3)&(f<=8)]*(f[1]-f[0]))
        for a,b in zip(X,Y):
            for start in range(0,n-L+1,L//2):
                x,y=a[start:start+L],b[start:start+L]
                scores['E'].append(np.mean(np.linalg.norm(x-y,axis=1)))
                scores['P'].append(np.linalg.norm(ps(x)-ps(y)))
                if rms(x)<=.06:scores['Q'].append(20*np.log10(1+100*rms(x-y)))
                elif rms(x)<.18:scores['C'].append(abs(c(x)-c(y)))
                else:
                    scores['A'].append(abs(rms(x)-rms(y)))
                    scores['D'].append(np.linalg.norm(np.cross(x,y),axis=1).mean()/rms(x))
        acc=MetricAccumulator()
        acc.update(X,Y,fs)
        for k,vals in scores.items():
            assert len(vals)==acc.counts()[k] and len(vals)>0
            np.testing.assert_allclose(np.mean(vals),acc.means()[k],rtol=0,atol=1e-12)
    print(fs,'Hz, reference operator, all six readouts and eligibility match across four regimes')
