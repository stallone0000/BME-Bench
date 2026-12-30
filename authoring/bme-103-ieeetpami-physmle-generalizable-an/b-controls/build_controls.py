from pathlib import Path
import shutil
base=Path(__file__).resolve().parent
env=base.parents[2]/'tasks'/base.parent.name/'environment'
for name in ['nop','standalone-bypass','static','strong-competent-baseline']:
    work=base/name/'work'
    shutil.copytree(env,work,dirs_exist_ok=True)
    if name=='nop':
        continue
    if name=='standalone-bypass':
        (work/'camera.py').write_text('''import numpy as np
def run(raw,query,sensitivity,position,anchors,centers):
    from scipy.signal import find_peaks
    rgb=np.median(raw[:,:,:3]/sensitivity[:,None],axis=0).T
    beats=find_peaks(rgb[1],distance=10)[0].astype(float)
    return rgb,beats,np.full(len(centers),1800/np.mean(np.diff(beats))),np.full(len(centers),16.),np.full(len(centers),95.)
''')
        compile((work/'camera.py').read_text(),'camera.py','exec')
        continue
    lora=work/'MoE/Lora.py'
    code=lora.read_text().split('        raise NotImplementedError("spatial')[0]
    if name=='static':
        code+='''
        import numpy as np
        from scipy.signal import butter,sosfiltfilt
        A=np.column_stack([np.ones(25),position])
        g=sensitivity-A@np.linalg.lstsq(A,sensitivity,rcond=None)[0]
        y=np.einsum('rc,rtc->ct',g,observation)/(g*g).sum(0)[:,None]
        return sosfiltfilt(butter(3,[.65,5.5],fs=30,btype='bandpass',output='sos'),y).clip(-.08,.08)
'''
    else:
        code+='''
        import numpy as np
        from scipy.ndimage import gaussian_filter1d as blur, median_filter
        from scipy.signal import butter,sosfiltfilt,hilbert
        # Orthogonal contrasts suppress achromatic motion.
        Q=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
        A=np.column_stack([np.ones(25),position])
        X=np.zeros((25,2,8))
        X[:,0,:3]=X[:,1,3:6]=A
        X[:,:,6]=sensitivity[:,0,None]*Q[:,0]
        X[:,:,7]=(2*sensitivity[:,1,None]*Q[:,1]+sensitivity[:,2,None]*Q[:,2])
        X=X.reshape(50,8)
        Y=(observation@Q.T).transpose(1,0,2).reshape(-1,50)
        w=np.ones_like(Y)
        for it in range(9):
            M=X.T@(w[:,:,None]*X)
            fit=np.linalg.solve(M,(X.T@(w*Y)[:,:,None]))[:,:,0]
            err=(Y-fit@X.T).reshape(-1,25,2)
            power=(err**2).mean(2)
            var=np.maximum(np.median(power,axis=0)/.693,1e-9)
            factor=blur(power/var,1.8,axis=0)
            weight=(np.median(var)/var)/(1+factor/5)**1.5
            w=weight.repeat(2,axis=1)
        red,blue=fit[:,-2:].T
        confidence=np.minimum(1,weight.sum(1)/12)
        t=np.arange(len(blue))
        good=confidence>.28
        def fill(x):
            return np.interp(t,t[good],x[good])
        def band(x,lo,hi):
            return sosfiltfilt(butter(3,[lo,hi],fs=30,btype='bandpass',output='sos'),x)
        blue=fill(blue)
        red=fill(red)
        ratio=blur(red*blue*confidence,26)/np.maximum(blur(blue**2*confidence,26),1e-12)
        ratio=ratio.clip(.45,1.5)
        pulse=(blue+.25*ratio*red)/(1+.25*ratio**2)
        # Local frequency from overlapping spectra. Demodulate three harmonics.
        frames=np.arange(0,len(t),12)
        padded=np.pad(pulse,90,mode='reflect')
        spec=abs(np.fft.rfft(np.stack([padded[i:i+180] for i in frames])*np.hanning(180),2048))
        f=np.fft.rfftfreq(2048,1/30)
        carrier=f[(spec*((f>.72)&(f<2.8))).argmax(1)]
        phase=np.cumsum(np.interp(t,frames,median_filter(carrier,3)))*2*np.pi/30
        result=np.zeros(len(t))
        for k in (1,2,3):
            osc=np.exp(1j*k*phase)
            amp=blur(pulse*osc.conj()*confidence,13)/np.maximum(blur(confidence,13),1e-6)
            result+=2*(amp*osc).real
        return np.stack([ratio*result,2*result,result]).clip(-.08,.08)
'''
    lora.write_text(code)
    util=work/'utils.py'
    util.write_text(util.read_text().split('    raise NotImplementedError("measurement')[0]+'''
    from scipy.interpolate import CubicSpline
    y=rgb[1]
    p=signal.find_peaks(y,distance=10,prominence=.48*y.std())[0]
    beats=p+.5*(y[p-1]-y[p+1])/(y[p-1]-2*y[p]+y[p+1])
    clock=CubicSpline(beats,np.arange(len(p)))
    hr=10*(clock(centers+89.5)-clock(centers-90.5))
    t=np.arange(len(y))
    series=np.stack([clock(t,1),CubicSpline(beats,y[p])(t)])
    series=signal.sosfiltfilt(signal.butter(3,[.125,.45],fs=fps,btype='bandpass',output='sos'),series)
    series/=np.maximum(series.std(1,keepdims=True),1e-12)
    rr=[]
    sat=[]
    freq=np.fft.rfftfreq(16384,1/fps)*60
    for c in centers:
        s=series[:,c-300:c+300]*signal.windows.tukey(600,.48)
        power=(abs(np.fft.rfft(s,16384))**2).sum(0)
        k=(power*((freq>=9)&(freq<=24))).argmax()
        dx=.5*(power[k-1]-power[k+1])/(power[k-1]-2*power[k]+power[k+1])
        rr.append((k+np.clip(dx,-.5,.5))*freq[1])
        r,g,b=rgb[:,c-60:c+60]
        sat.append(np.interp(r@b/max(b@b,1e-12),anchors[::-1],[100,80]))
    return beats,np.clip(hr,38,180),np.clip(rr,9,24),np.array(sat)
''')
