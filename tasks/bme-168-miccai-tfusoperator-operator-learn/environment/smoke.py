import numpy as np
from run import load, execute

r=np.random.default_rng(8)
u=np.tile([0.,0.,1.],(16,1))
F=np.array([250000.,400000.,500000.])
def codes(n):
    return np.exp(2j*np.pi*r.random((3,n,16)))/16
def sample():
    return dict(epoch=np.array(0), response=np.zeros((32,16)), shocks=np.zeros((8,8)),
                capacity=np.ones((12,)*3), absorption=np.ones((12,)*3),
                conductance=np.zeros((3,12,12,12)), retain=np.array(.8),
                gain=np.zeros((32,8)), windows=np.full((8,1728),1/1728), dwell=np.ones((3,2)),
                ff=np.ones((3,16,12,12,12),np.float32),
                ct=np.full((16,12,12,12),.35,np.float32),
                hz=F, axis=u, pos=48-44*u, skull_center=48-26*u,
                pilot=codes(256), pv=r.integers(1728,size=(3,256)),
                coarse=r.uniform(.03,.2,(3,256)), ps=np.full(3,.008),
                burst=codes(48*7).reshape(3,48,7,16),
                bv=r.integers(1728,size=(3,48)), fine=r.uniform(.03,.2,(3,48,7)),
                fs=np.full(3,.003), drive=codes(2))
if __name__=='__main__':
    execute(load(),sample())
    print('Interface OK. Dummy readings have no physical target.')
