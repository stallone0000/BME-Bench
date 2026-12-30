import numpy as np
from scans import exam,linear,replay
from detector import Response

worst=0.
for i in range(12):
    for data,x,d,b,H in exam(i):
        if not data['epoch']:
            m = np.ones((2,len(b)))
        data.update(memory=m,flat=b)
        det=Response(data)
        det.d=d
        length=linear(data,x,d)
        clean,m=replay(data,x,d,np.zeros_like(b),m)
        data['y']=clean*data['valid']
        soft,I=det.soft,det.I
        direct=I*(soft*np.exp(-.036*length)+(1-soft)*np.exp(-.018*length))
        recovered=det.initial_lengths(data,direct)
        worst=max(worst,abs(recovered-length).max())
        assert abs(det.readout(length)[0]-H).max()<1e-10
        g=np.random.default_rng(i).normal(size=length.shape)
        assert abs((det.project(x)*g).sum()-(det.backproject(g)*x).sum())<1e-9
assert worst<1e-10
print('24 rotations, maximum inverse error',worst)
