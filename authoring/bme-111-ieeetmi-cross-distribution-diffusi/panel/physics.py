import numpy as np
from scans import exam,project,linear,replay
from detector import Response
worst=np.zeros(4)
for i in range(12):
    for data,x,d,b,H in exam(i):
        if not data['epoch']:
            m = np.ones((2,len(b)))
        data.update(memory=m,flat=b)
        det=Response(data)
        det.d=d
        length=linear(project(data,x),d)
        clean,m,_=replay(data,x,d,np.zeros_like(b),m)
        data['y']=clean*data['valid']
        soft,I=det.soft,det.I
        direct=I*(soft*np.exp(-.036*length)+(1-soft)*np.exp(-.018*length))
        recovered=det.initial_lengths(data,direct)
        pred,flux,absorption=det.readout(length)
        rng=np.random.default_rng(231+i)
        g=rng.normal(size=length.shape)
        u=rng.normal(size=length.shape)
        step=1e-4
        fd=(det.readout(length+step*u)[0]-det.readout(length-step*u)[0])/(2*step)
        worst=np.maximum(worst,[abs(recovered-length).max(),abs(pred-H).max(),
                 abs((det.project(x)*g).sum()-(det.backproject(g)*x).sum()),
                 abs((fd*g).sum()-(det.pullback(g,flux,absorption)*u).sum())])
print('24 rotations, max inverse, forward, adjoint and directional derivative errors',worst)
assert (worst<[1e-10,1e-10,1e-9,1e-6]).all()
