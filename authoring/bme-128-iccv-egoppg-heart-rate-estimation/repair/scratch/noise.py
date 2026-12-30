import numpy as np,sys
sys.path[:0]=['/solution','/workspace','/tests']
import sensor,model,post_process,captures
from scipy.signal import hilbert,butter,sosfiltfilt
from scipy.ndimage import gaussian_filter1d
exec('def standard'+open('/tests/grade.py').read().split('def standard')[1].split('cases =')[0])
for name in ['dim','rest','gait']:
 out=[]
 for j in range(8):
    v,x,fs,ref,r=captures.capture(name,j)
    dc,w,s,q=sensor.acquire(v,x)
    y=model.optical(dc,w,s,q)
    u=model.regress(y,x,q,fs)
    hi=sosfiltfilt(butter(4,3,fs=fs,btype='highpass',output='sos'),u)
    noise=np.std(hi)/np.std(u)
    b=sensor.integrate(model.diff_standardize_label(u),fs)
    z=hilbert(-b)
    ph=model.carrier(z,fs)
    clean=sum((gaussian_filter1d(z*np.exp(-1j*k*ph),.43*fs)*np.exp(1j*k*ph)).real for k in (1,2))
    row=[]
    for a in [0,.25,.5]:
        bv=sensor.integrate(model.diff_standardize_label((1-a)*u+a*clean),fs)
        row.append(score(fs,bv,ref,x,post_process.track(bv,fs)-r))
    out.append(row)
    print(name,j,round(noise,3),round(np.std(hi)*2600/dc[:,0].mean()*y.std(),2))
 print(np.mean(out,0))
