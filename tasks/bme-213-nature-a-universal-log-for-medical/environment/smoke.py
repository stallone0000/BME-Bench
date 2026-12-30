"""One clean, synthetic invocation. Only checks the interface."""
import numpy as np
import pandas as pd
from waveforms import link, PPGRecording
from beat_overlay import detect

rows = []
for key,(s,kind,g,r) in enumerate([(0,"alert",4,"Change Ablett score"),
                                   (-60,"alert",3,"No Idea"),
                                   (-30000,"alert",3,"False Alert"),
                                   (-50000,"stable",3,None)]):
    rows += [(key,"open",0,s,kind,None,None),(key,"review",1,None,None,g,r)]
frame = pd.DataFrame(rows,columns=["event","field","revision","second","kind","grade","reason"])
ids = np.asarray(link(frame))
assert ids.shape==(4,1) and ids.dtype.kind in 'iu'
t = np.arange(3000)/100
data = np.column_stack([np.cos(4*np.pi*t),np.sin(2*t),np.sin(3*t)])
data.flags.writeable = False
x = np.asarray(PPGRecording(data).recover())
assert x.shape==(3000,) and x.dtype.kind=='f' and np.isfinite(x).all()
x.flags.writeable = False
p = np.asarray(detect(x))
assert p.ndim==1 and p.dtype.kind in 'iu' and 4<=len(p)<=100
print("interface OK")
