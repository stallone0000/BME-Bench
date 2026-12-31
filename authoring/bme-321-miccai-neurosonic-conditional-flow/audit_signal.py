import numpy as np
from pathlib import Path
import sys
a=Path(__file__).resolve().parent
sys.path.insert(0,str(a.parents[1]/'tasks'/a.name/'tests'))
from score import spectrum,errors
from phantom import record
p,g,d=record(40123,4,128)
signal=[]
for j in range(128*128):
    k,r=divmod(j,128)
    gain=g[:,k]*(1-r/128)+g[:,min(127,k+1)]*(r/128)
    harmonics=np.array((1,4,8,12))
    phase=2*np.pi*(j%32)/32
    signal.append(gain@(np.sin(phase*harmonics)+.5*np.sin(phase*(harmonics+1))))
window=.5-.5*np.cos(2*np.pi*np.arange(256)/255)
ref=np.array([np.abs(np.fft.fft(window*signal[j:j+256]))[:129]/64 for j in range(0,len(signal)-255,128)])
print('FFT max error',abs(ref-spectrum(g)).max())
assert np.allclose(ref,spectrum(g),rtol=0,atol=2e-14)
assert (errors(g,g,d,d)==0).all()
for seed in [8193,2183825924,2064982828,313197049]:
    for i in range(12):
        p,g,d=record(seed,i)
        assert np.isfinite(g).all() and g.max()<=1.3**1.6 and g.min()>=0
        assert abs(d).max()<=1 and np.all(p['eeg'][~p['valid']]==0)
        assert all(arr.dtype==np.float64 for k,arr in p.items() if k!='valid')
        assert p['valid'].dtype==bool and p['valid'].any(axis=0).all()
print('48 input records passed geometry, dtype, dropout and range checks')
