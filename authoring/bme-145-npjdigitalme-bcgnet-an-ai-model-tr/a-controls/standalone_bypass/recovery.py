"""Load-modulated robust FIR, matched beat recovery and adaptive spectral subtraction."""
import numpy as np
from scipy import signal, ndimage, fft


def filt(x,band,mode='band',fs=500,order=5):
    return signal.sosfiltfilt(signal.butter(order,band,fs=fs,btype=mode,output='sos'),x)


def cancel(y,ref,p):
    # Robust identification. Constrain DC leakage via a small ridge.
    x=filt(ref,10,'high')
    design=np.lib.stride_tricks.sliding_window_view(np.pad(x,(20,0)),21)
    design=np.column_stack([design,design*(p[:,None]-1)])
    target=filt(y,10,'high')
    w=np.ones(len(y))
    for _ in range(4):
        a=design.T*w
        coef=np.linalg.solve(a@design+.015*np.eye(42),a@target)
        err=target-design@coef
        w=np.minimum(1,2.2*np.median(abs(err))/np.maximum(abs(err),1e-8))
    base,change=np.split(coef,2)
    return (y-signal.lfilter(base[::-1],1,ref)-(p-1)*signal.lfilter(change[::-1],1,ref))/p


def matched(c,fs):
    rough=signal.find_peaks(c,distance=int(.43*fs),height=np.quantile(c,.985)*.44)[0]
    grid=np.arange(-int(fs*.145),int(fs*.25)+1)
    idx=rough[(rough>=-grid.min())&(rough<len(c)-grid.max())]
    tpl=np.median(c[idx[:,None]+grid],axis=0)
    correlation=signal.correlate(c,tpl,'valid',method='fft')
    k=signal.find_peaks(correlation,distance=int(.43*fs),height=.42*(tpl@tpl))[0]
    y=correlation
    offset=.5*(y[k+1]-y[k-1])/(2*y[k]-y[k+1]-y[k-1]+1e-15)
    return (k+offset-grid.min())/fs


def force(pad,witness,preload):
    p=np.interp(np.arange(len(pad)),np.arange(len(preload))*125,preload)
    x=cancel(pad.astype(float),witness.astype(float),p)
    # Cardiac matched filtering and pulse-window shrinkage.
    c=filt(x,[.84,24.5],order=6)
    times=matched(filt(c,[3,22]),500)
    gate=np.zeros_like(x)
    for t in times:
        lo,hi=max(int(t*500)-100,0),min(int(t*500)+158,len(x))
        gate[lo:hi]=np.interp(np.arange(lo,hi)/500-t,[-.2,-.14,.21,.31],[0,1,1,0])
    cardiac=signal.resample_poly(c*gate,1,10)
    # Respiratory antialiasing and hydrostatic drift rejection.
    slow=signal.resample_poly(x-c*gate,1,25)
    flow=filt(np.pad(slow,300,mode='reflect'),[.085,.76],fs=20,order=6)[300:-300:10]
    # Colored noise floor is estimated in the pre-load domain.
    freq,_,z=signal.stft(filt(x,[32,193])*p,500,nperseg=128,noverlap=96)
    power=np.abs(z)**2
    floor=np.quantile(power,.3,axis=1,keepdims=True)/(-np.log(.7))
    snr=ndimage.gaussian_filter(power/(floor+1.e-15),(.78,1.55))
    gain=np.clip(1-1.25/np.maximum(snr,1.e-12),0,1)
    s=signal.istft(z*gain,500,nperseg=128,noverlap=96)[1][:len(x)]/p
    return np.clip(flow,-5,5),np.clip(cardiac,-3,3),np.clip(signal.resample_poly(s,4,5),-3,3)


def transfer(flow,cardiac):
    times=matched(signal.resample_poly(cardiac.astype(float),10,1),500)
    rr=np.diff(times)
    typ=ndimage.median_filter(rr,9,mode='nearest')
    ok=(rr>.7*typ)&(rr<1.32*typ)&(rr>.4)&(rr<1.55)
    hr=60/np.interp(np.arange(len(flow)*2)/4,times[1:][ok],rr[ok])
    x=np.pad(flow.astype(float),80,mode='reflect')
    freq=fft.rfftfreq(len(x),d=.5)
    response=np.interp(freq,[0,.07,.105,.57,.8],[0,0,1,1,0])
    v=fft.irfft(fft.rfft(x)*response/(2j*np.pi*np.maximum(.001,freq)),2*len(x))[160:-160]
    v=(v-v[24:-24].mean())/v[24:-24].std()
    return np.clip(hr,30,180),np.clip(v,-5,5)
