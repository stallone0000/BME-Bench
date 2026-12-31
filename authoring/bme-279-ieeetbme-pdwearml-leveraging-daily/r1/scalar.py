import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from kernels import FeatureExtractWithProcess1, domains
from verify import score_triplet_vectorized, ref_process_record
from workloads import generate_triplet, REGIME_SPECS

def readout(window,fs):
    rms, f, psd, ac = domains(window-window.mean(0),fs)
    power = psd[0,:, (f>=3)&(f<=8)]
    lag = ac[0].sum(0)[13*fs//100:30*fs//100+1]
    return (np.linalg.norm(window)/np.sqrt(len(window)), np.sqrt(max(lag.max(),0)),
            np.sqrt(power*fs/min(256,len(window))))

for fs in [100,200]:
    for i,spec in enumerate(REGIME_SPECS):
        x,t = generate_triplet(spec,fs,9091+i)
        ref = np.stack([FeatureExtractWithProcess1(slot,fs)[:,:3] for slot in t])
        np.testing.assert_array_equal(ref, np.stack([ref_process_record(slot,fs) for slot in t]))
        output = np.stack([FeatureExtractWithProcess1(slot,fs)[:,:3] for slot in x])
        rows=[[] for _ in range(5)]
        L=3*fs//2
        for a,b in zip(ref,output):
            for j in range(0,len(a)-L+1,L//2):
                u,v=a[j:j+L],b[j:j+L]
                r,c,p=readout(u,fs)
                y,d,q=readout(v,fs)
                rows[0].append(np.linalg.norm(u-v,axis=1).mean())
                if r<=.04:
                    rows[1].append(y)
                elif r>=.18:
                    rows[2].append(abs(r-y))
                else:
                    rows[3].append(abs(c-d))
                rows[4].append(np.linalg.norm(p-q))
        diff=[]
        for a,b in zip(rows,score_triplet_vectorized(ref,output,fs)):
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
            diff.append(abs(a-b).max(initial=0))
        print(fs,spec['name'],max(diff))
