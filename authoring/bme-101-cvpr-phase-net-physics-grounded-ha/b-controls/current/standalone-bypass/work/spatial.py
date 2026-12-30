import numpy as np
def standalone(frames):
    d=-np.log(np.maximum(frames[...,:3],1.e-8)/frames[...,3:6])
    signal=np.median((d[...,1]-.5*(d[...,0]+d[...,2]))/frames[...,6],axis=(1,2))
    hz=np.fft.rfftfreq(len(signal),1/30)
    power=abs(np.fft.rfft(signal))*((hz>=.75)&(hz<=2.5))
    return np.column_stack([signal,np.full(len(signal),60*hz[power.argmax()])])
