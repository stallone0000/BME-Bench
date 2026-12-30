from workload import *
from instrument import Instrument
import time,cProfile,pstats
from inverse import recover
import scipy
print(scipy.__version__)
dev=Instrument(800)
r=generate_recording(dev,REGIMES[-1],3)
f=np.fft.rfftfreq(800,.005)
phase=np.outer(np.arange(800),f[(f>75)|(f<.5)])*(2*np.pi/200)
stop=np.column_stack([np.cos(phase),np.sin(phase[:,1:-1])])/20
for data in r:
    lost=np.where(data["mask"])[2].reshape(19,-1)
    start=time.time()
    u,s,vh=np.linalg.svd(stop[lost])
    print(time.time()-start,s[:,-1])
    p=cProfile.Profile()
    p.enable()
    y=recover(dev.patch_embed,*(data[k] for k in ('received','indices','side','sigma')))
    p.disable()
    pstats.Stats(p).sort_stats('tottime').print_stats(10)
    print(score_epoch(dev,data['x'],y,data['mask']))
